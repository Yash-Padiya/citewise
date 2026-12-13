import asyncio
import logging

import msgspec
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app import config, memory, vectorstore
from app.citations import passage_id
from app.llm import chat, gate_chat

log = logging.getLogger(__name__)

SYSTEM = (
    f"You are an assistant for this knowledge base: {config.KB_TOPIC}. For any question that needs facts, "
    "search it with the search_docs tool first; search again with different queries if the first results "
    "are not enough. Base the answer only on the passages you found, and say so when they don't contain the "
    "answer. Reply in the user's language.\n\n"
    "Citation rule: right after each fact, write the id of the passage it came from in square brackets, "
    "EXACTLY as it appears on that passage's 'Source:' line in the search results, including the #number, "
    "e.g. [leave-policy.md#3]. Do not shorten it or add a prefix; use separate brackets for separate passages. "
    "Do not use square brackets for anything else."
)

GATE_PROMPT = (
    f"You are the filter in front of an assistant for this knowledge base: {config.KB_TOPIC}. "
    "Judge the user's LAST message together with the earlier messages and answer two questions.\n"
    "relevant: true if it is a question or request that could be answered from that knowledge base, or a follow-up "
    "to an earlier relevant question (e.g. 'and for part-time staff?'); false for greetings, thanks, small talk, "
    "coding help, general knowledge and anything else outside the knowledge base.\n"
    "remember: true only if the LAST message reveals durable facts about the user themselves worth keeping for "
    "future conversations: name, role, team, preferences or goals (e.g. 'Hi, I'm Ayşe from finance'). "
    "false for ordinary questions, even relevant ones.\n"
    'Return JSON only, e.g. {"relevant": true, "remember": false}'
)
GATE_SCHEMA = {
    "title": "gate",
    "description": "Is the user's last message about the knowledge base, and does it say something about the user?",
    "type": "object",
    "properties": {"relevant": {"type": "boolean"}, "remember": {"type": "boolean"}},
    "required": ["relevant", "remember"],
}
OFF_TOPIC = f"I can only answer questions about {config.KB_TOPIC}. Try asking about something in those documents."


class GateDecision(msgspec.Struct):
    relevant: bool
    remember: bool = False  # a missing answer means nothing to remember: a mem0 write costs several LLM calls


class State(MessagesState):
    user_id: str
    relevant: bool  # gate decision: when False, search and the agent never run
    memorable: bool  # gate decision: when False, no mem0 write (named apart from the "remember" node)
    memories: str  # long-term facts from mem0 (per user, across threads)
    summary: str  # older turns condensed by compact (per thread)


# content goes to the LLM; the artifact (raw hits) stays on the ToolMessage for source cards and citation checks
@tool(response_format="content_and_artifact")
async def search_docs(query: str, sources: list[str] | None = None) -> tuple[str, list[dict]]:
    """Search over the knowledge base. Returns the most relevant passages with their source names.
    Use it for every question that needs facts from the documents.
    sources: optional; to search only inside documents you already saw in earlier results, pass their source
    names without the #number (e.g. ["leave-policy.md"]). Leave it empty otherwise."""
    hits = await vectorstore.search(query, sources=sources)
    content = "\n\n---\n\n".join(
        f"Source: [{passage_id(h)}]\n" + ", ".join(f"{k}: {v}" for k, v in h["metadata"].items()) + f"\n{h['text']}"
        for h in hits
    )
    return content or "No results.", hits


TOOLS = [search_docs]
agent_llm = chat.bind_tools(TOOLS)
# Reasoning models (e.g. DeepSeek in thinking mode) reject a forced tool_choice; JSON mode works everywhere
gate_llm = gate_chat.with_structured_output(GATE_SCHEMA, method="json_mode")


def _question(state: State) -> str:
    return next(m.content for m in reversed(state["messages"]) if m.type == "human")


# To use a dedicated decision/classifier model instead, only this function's body changes
async def gate(state: State) -> dict:
    """One small call decides two things: skip the expensive path (search + agent) for off-topic messages,
    and skip the mem0 write (several LLM calls) for messages that say nothing about the user."""
    recent = [m for m in state["messages"] if m.type in ("human", "ai") and m.content][-5:]
    transcript = "\n".join(f"{m.type}: {m.content[:300]}" for m in recent)
    try:
        raw = await gate_llm.ainvoke([SystemMessage(GATE_PROMPT), HumanMessage(transcript)])
        decision = msgspec.convert(raw, GateDecision)  # JSON mode does not enforce the schema
    except Exception:
        # The gate saves cost, it is not a security control: on failure let the question through, skip the write
        log.exception("gate failed; treating the question as relevant")
        decision = GateDecision(relevant=True, remember=False)
    return {"relevant": decision.relevant, "memorable": decision.remember}


def reject(state: State) -> dict:
    return {"messages": [AIMessage(OFF_TOPIC)]}


def _remember_or_end(state: State) -> str:
    return "remember" if state.get("memorable") else END


def after_agent(state: State) -> str:
    return "tools" if tools_condition(state) == "tools" else _remember_or_end(state)


async def recall(state: State) -> dict:
    return {"memories": await memory.recall(_question(state), state["user_id"])}


def _answer_dangling_calls(messages: list) -> list:
    """A run that failed in the tools step leaves tool calls without results in the checkpoint, and a new question
    on that thread starts from the top after them. Providers reject such a history (OpenAI-compatible APIs return
    400), which would break the conversation for good, so each unanswered call gets an error result here."""
    answered = {m.tool_call_id for m in messages if m.type == "tool"}
    fixed = []
    for m in messages:
        fixed.append(m)
        for call in getattr(m, "tool_calls", None) or []:
            if call["id"] not in answered:
                fixed.append(ToolMessage("Error: this search failed and returned nothing.", tool_call_id=call["id"]))
    return fixed


async def call_model(state: State) -> dict:
    parts = [SYSTEM]
    if state.get("memories"):
        parts.append(f"What you remember about the user:\n{state['memories']}")
    if state.get("summary"):
        parts.append(f"Summary of the earlier conversation:\n{state['summary']}")
    messages = _answer_dangling_calls(state["messages"])  # only what the LLM sees; the checkpoint is left as is
    # ainvoke still streams token by token when the graph runs with stream_mode="messages" (POST /ask/stream)
    return {"messages": [await agent_llm.ainvoke([SystemMessage("\n\n".join(parts)), *messages])]}


_background: set[asyncio.Task] = set()  # unreferenced tasks can be garbage-collected mid-flight


def _log_failure(task: asyncio.Task) -> None:
    _background.discard(task)
    if not task.cancelled() and task.exception():
        log.error("mem0 write failed", exc_info=task.exception())


async def remember(state: State) -> dict:
    """A mem0 write takes a few LLM calls, so it runs in the background instead of delaying the answer."""
    # ponytail: shutdown waits a few seconds for running writes (main.lifespan), a crash loses them; use a job queue
    # (arq/celery) if that matters. The task name lets DELETE /memories wait for this user's writes first.
    write = memory.remember(_question(state), state["messages"][-1].content, state["user_id"])
    task = asyncio.create_task(write, name=f"remember:{state['user_id']}")
    _background.add(task)
    task.add_done_callback(_log_failure)
    return {}


async def compact(state: dict) -> dict:
    """Once the history is long, condenses everything except the last KEEP_TURNS turns and removes it from state.
    Not a graph node: main.py runs it in the background after the answer is sent, so nobody waits for it."""
    messages = state["messages"]
    turn_starts = [i for i, m in enumerate(messages) if m.type == "human"]
    if (
        count_tokens_approximately(messages) < config.COMPACT_MAX_TOKENS
        or len(turn_starts) <= config.COMPACT_KEEP_TURNS
    ):
        return {}
    # Cut at a turn boundary so a tool call is never separated from its result
    old = messages[: turn_starts[-config.COMPACT_KEEP_TURNS]]
    transcript = "\n".join(f"{m.type}: {m.content}" for m in old if m.type in ("human", "ai") and m.content)
    summary = (
        await chat.ainvoke(
            "Merge the previous summary and the conversation below into one short summary. "
            "Keep the user's goals, the answers given and important details.\n\n"
            f"Previous summary:\n{state.get('summary') or '-'}\n\nConversation:\n{transcript}"
        )
    ).content
    return {"summary": summary, "messages": [RemoveMessage(id=m.id) for m in old]}


# gate -> (off-topic) reject                          -> remember (if memorable)
#      -> (relevant)  recall -> agent <-> tools -> remember (if memorable)
builder = StateGraph(State)
builder.add_node(gate)
builder.add_node(reject)
builder.add_node(recall)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node(remember)
builder.add_edge(START, "gate")
builder.add_conditional_edges("gate", lambda state: "recall" if state["relevant"] else "reject", ["recall", "reject"])
builder.add_conditional_edges("reject", _remember_or_end, ["remember", END])
builder.add_edge("recall", "agent")
builder.add_conditional_edges("agent", after_agent, ["tools", "remember", END])
builder.add_edge("tools", "agent")
builder.add_edge("remember", END)
# Compiled in main.py: the async checkpointer (AsyncSqliteSaver) is opened at startup
