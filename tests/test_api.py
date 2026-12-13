"""The ask flow end to end through the real graph and checkpointer, with fake models, memory and search."""

import asyncio
import json
import re
import uuid
from typing import Any

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from pydantic import Field

from app import agent, history, main, memory, vectorstore

HIT = {"doc_id": "d1", "source": "leave-policy.md", "text": "New employees get 20 days.", "score": 0.9}
HIT |= {"start": 0, "end": 26, "metadata": {}}


def search_call(query: str, id: str = "call-1") -> AIMessage:
    return AIMessage("Let me check.", tool_calls=[{"name": "search_docs", "args": {"query": query}, "id": id}])


def check_tool_results(messages: list) -> None:
    """Like OpenAI-compatible APIs: tool calls must be answered before the next non-tool message."""
    unanswered: set[str] = set()
    for m in messages:
        if m.type == "tool":
            unanswered.discard(m.tool_call_id)
        elif unanswered:
            raise ValueError("400: an assistant message with 'tool_calls' must be followed by tool messages")
        if m.type == "ai":
            unanswered = {c["id"] for c in m.tool_calls}


class FakeChat(BaseChatModel):
    """Streams scripted replies word by word; `pause`, if given, holds the reply after its first word."""

    replies: list[AIMessage]
    seen: list[list] = Field(default_factory=list)  # the messages sent on each call
    pause: Any = None

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, *args, **kwargs) -> ChatResult:
        raise NotImplementedError  # the graph always streams

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        check_tool_results(messages)
        self.seen.append(messages)
        reply = self.replies.pop(0)
        for i, word in enumerate(re.split(r"(\s)", reply.content)):
            yield ChatGenerationChunk(message=AIMessageChunk(content=word))
            if i == 0 and self.pause:
                await self.pause.wait()
        for i, call in enumerate(reply.tool_calls):
            chunk = {"name": call["name"], "args": json.dumps(call["args"]), "id": call["id"], "index": i}
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[chunk]))


class FakeGate:
    relevant = True

    async def ainvoke(self, messages):
        return {"relevant": self.relevant}


@pytest.fixture
def llm(monkeypatch):
    fake = FakeChat(replies=[])
    monkeypatch.setattr(agent, "agent_llm", fake)
    monkeypatch.setattr(agent, "gate_llm", FakeGate())

    async def recall(question, user_id):
        return ""

    async def remember(question, answer, user_id):
        pass

    async def search(query, k=4, sources=None):
        return [HIT]

    monkeypatch.setattr(memory, "recall", recall)
    monkeypatch.setattr(memory, "remember", remember)
    monkeypatch.setattr(vectorstore, "search", search)
    return fake


@pytest.fixture
async def client(qdrant, llm):
    async with main.lifespan(main.app):
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


def events(body: str) -> list[tuple[str, dict]]:
    out = []
    for block in body.strip().split("\n\n"):
        event, data = block.split("\n")
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def question(text: str = "How many vacation days?", thread_id: str | None = None) -> dict:
    return {"question": text, "user_id": "ada", "thread_id": thread_id or str(uuid.uuid4())}


async def test_stream_tokens_reset_status_and_done(client, llm):
    llm.replies = [search_call("vacation days"), AIMessage("New employees get 20 days [leave-policy.md].")]
    body = question()
    res = await client.post("/ask/stream", json=body)
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/event-stream")
    evs = events(res.text)

    assert evs[0] == ("status", {"stage": "start", "thread_id": body["thread_id"]})
    names = [e for e, _ in evs]
    reset = names.index("reset")
    assert "".join(d["text"] for e, d in evs[:reset] if e == "token") == "Let me check."  # discarded by the UI
    assert evs[reset + 1] == ("status", {"stage": "search", "query": "vacation days"})
    streamed = "".join(d["text"] for e, d in evs[reset:] if e == "token")
    assert streamed == "New employees get 20 days [leave-policy.md]."

    event, done = evs[-1]
    assert event == "done" and names.count("done") == 1
    assert done["answer"] == "New employees get 20 days [1]."
    assert [s["source"] for s in done["sources"]] == ["leave-policy.md"]
    assert done["unverified"] == [] and done["relevant"] is True and done["thread_id"] == body["thread_id"]
    stored = history.messages(body["thread_id"])[-1]
    assert stored == {"role": "assistant", "answer": done["answer"], "sources": done["sources"], "unverified": []}


async def test_ask_json_returns_what_stream_done_returns(client, llm):
    llm.replies = [AIMessage("No search needed [made-up.md].")]
    res = await client.post("/ask", json=question())
    assert res.status_code == 200
    data = res.json()
    assert set(data) == {"answer", "sources", "unverified", "thread_id", "relevant"}
    assert data["answer"] == "No search needed [?]." and data["unverified"] == ["made-up.md"]


async def test_off_topic_streams_no_tokens(client, llm, monkeypatch):
    monkeypatch.setattr(agent.gate_llm, "relevant", False)
    evs = events((await client.post("/ask/stream", json=question("hi!"))).text)
    assert [e for e, _ in evs] == ["status", "done"]
    assert evs[-1][1]["relevant"] is False and evs[-1][1]["answer"] == agent.OFF_TOPIC


async def test_disconnect_does_not_cancel_and_reattach_replays(client, llm):
    llm.pause = asyncio.Event()
    llm.replies = [AIMessage("Twenty days.")]
    body = question()
    run = await main.start(main.AskIn(**body))

    # A client reads the first token, then goes away (e.g. opens a source page)
    stream = run.follow()
    async for chunk in stream:
        if chunk.startswith(b"event: token"):
            break
    await stream.aclose()

    res = await client.post("/ask", json=question("Again?", body["thread_id"]))
    assert res.status_code == 409  # still answering

    # Re-attaching replays what was missed, then follows live until done
    reattach = asyncio.create_task(client.get(f"/users/ada/conversations/{body['thread_id']}/stream"))
    await asyncio.sleep(0.05)
    llm.pause.set()
    evs = events((await reattach).text)
    assert "".join(d["text"] for e, d in evs if e == "token") == "Twenty days."
    assert evs[-1][0] == "done"

    assert (await run.task)["answer"] == "Twenty days."
    assert history.messages(body["thread_id"])[-1]["answer"] == "Twenty days."
    assert body["thread_id"] not in main.active


async def test_reattach_when_not_running(client, llm):
    llm.replies = [AIMessage("Done.")]
    body = question()
    await client.post("/ask", json=body)
    url = f"/users/ada/conversations/{body['thread_id']}/stream"
    evs = events((await client.get(url)).text)
    assert evs == [("done", {"answer": "Done.", "sources": [], "unverified": [], "thread_id": body["thread_id"]})]
    assert (await client.get(f"/users/bob/conversations/{body['thread_id']}/stream")).status_code == 404

    # The process restarted mid-answer: the question is stored, nothing is generating it any more
    # Off the event loop, as the app does: a blocking write would stall the background tidy that holds the db
    await asyncio.to_thread(history.start, "interrupted", "ada", "Lost?")
    evs = events((await client.get("/users/ada/conversations/interrupted/stream")).text)
    assert [e for e, _ in evs] == ["error"]


async def test_failed_tool_step_does_not_break_the_conversation(client, llm, monkeypatch):
    async def search_down(query, k=4, sources=None):
        raise RuntimeError("qdrant is down")

    monkeypatch.setattr(vectorstore, "search", search_down)
    llm.replies = [search_call("vacation days"), search_call("leave", id="call-2")]
    body = question()
    evs = events((await client.post("/ask/stream", json=body)).text)
    assert evs[-1] == ("error", {"detail": "Could not generate an answer"})
    assert history.messages(body["thread_id"])[-1]["answer"] == main.FAILED["answer"]
    assert (await client.post("/ask", json=question(thread_id=body["thread_id"]))).status_code == 502

    # The checkpoint now ends with a tool call that has no result. LangGraph starts the next question from the top,
    # after it; without the fix the provider (FakeChat, like OpenAI) rejects the history on every later question.
    state = await main.graph.aget_state({"configurable": {"thread_id": body["thread_id"]}})
    assert any(m.type == "ai" and m.tool_calls for m in state.values["messages"])
    llm.replies = [AIMessage("Sorry, search was down earlier. 20 days [leave-policy.md].")]
    monkeypatch.setattr(vectorstore, "search", lambda query, k=4: asyncio.sleep(0, [HIT]))
    res = await client.post("/ask", json=question("Try again", body["thread_id"]))
    assert res.status_code == 200
    sent = llm.seen[-1]
    assert [m.type for m in sent].count("tool") == 2  # one synthetic error result per failed attempt
