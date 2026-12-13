"""Gate decisions and the graph routing they drive, with a faked gate model (no LLM)."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END

from app import agent, memory


class FakeGate:
    def __init__(self, reply):
        self.reply = reply

    async def ainvoke(self, messages):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def writes(monkeypatch):
    """Records mem0 writes instead of calling mem0."""
    calls = []

    async def remember(question, answer, user_id):
        calls.append((question, answer, user_id))

    monkeypatch.setattr(memory, "remember", remember)
    return calls


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ({"relevant": True, "remember": False}, (True, False)),
        ({"relevant": False, "remember": True}, (False, True)),
        ({"relevant": False}, (False, False)),  # a missing "remember" means no write
        ({"relevant": "yes", "remember": True}, (True, False)),  # malformed: fail open, no write
        (TimeoutError("gateway down"), (True, False)),
    ],
)
async def test_gate_decision(monkeypatch, reply, expected):
    monkeypatch.setattr(agent, "gate_llm", FakeGate(reply))
    out = await agent.gate({"messages": [HumanMessage("hi")]})
    assert (out["relevant"], out["memorable"]) == expected


@pytest.mark.parametrize(("remember", "expected_writes"), [(True, 1), (False, 0)])
async def test_off_topic_message_is_remembered_only_when_memorable(monkeypatch, writes, remember, expected_writes):
    monkeypatch.setattr(agent, "gate_llm", FakeGate({"relevant": False, "remember": remember}))
    graph = agent.builder.compile(checkpointer=InMemorySaver())
    result = await graph.ainvoke(
        {"messages": [("user", "Hi, I'm Ayşe from finance")], "user_id": "ayse"},
        {"configurable": {"thread_id": f"t-{remember}"}},
    )
    await asyncio.gather(*agent._background)
    assert result["messages"][-1].content == agent.OFF_TOPIC
    assert len(writes) == expected_writes
    if writes:
        assert writes[0] == ("Hi, I'm Ayşe from finance", agent.OFF_TOPIC, "ayse")


def test_routing_after_the_agent():
    answer = AIMessage("Twenty days [leave.md].")
    tool_call = AIMessage("", tool_calls=[{"name": "search_docs", "args": {"query": "leave"}, "id": "1"}])
    assert agent.after_agent({"messages": [tool_call], "memorable": True}) == "tools"
    assert agent.after_agent({"messages": [answer], "memorable": True}) == "remember"
    assert agent.after_agent({"messages": [answer], "memorable": False}) == END
    assert agent.after_agent({"messages": [answer]}) == END  # threads checkpointed before the field existed
