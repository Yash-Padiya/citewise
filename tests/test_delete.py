"""Deleting conversations and memories, and the shutdown wait for mem0 writes. No LLM: mem0 is faked."""

import asyncio
import logging
import uuid
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from mem0.memory.storage import SQLiteManager

from app import agent, history, main, memory


@pytest.fixture
async def client(qdrant):
    """The app with its real lifespan (in-process Qdrant, SQLite checkpointer in the test temp dir)."""
    async with main.lifespan(main.app):
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


async def make_conversation(user: str) -> str:
    """A conversation as /ask leaves it: history rows plus a checkpointed thread."""
    cid = str(uuid.uuid4())
    history.start(cid, user, "How many vacation days?")
    history.finish(cid, {"answer": "Twenty.", "sources": [], "unverified": []})
    state = {"messages": [HumanMessage("How many vacation days?"), AIMessage("Twenty.")], "user_id": user}
    await main.graph.aupdate_state({"configurable": {"thread_id": cid}}, state, as_node="remember")
    return cid


async def test_delete_conversation(client):
    cid = await make_conversation("alice")
    cfg = {"configurable": {"thread_id": cid}}

    assert (await client.delete(f"/users/bob/conversations/{cid}")).status_code == 404  # not the owner

    main.active[cid] = None  # only membership matters to the endpoint
    try:
        assert (await client.delete(f"/users/alice/conversations/{cid}")).status_code == 409  # answering
    finally:
        main.active.pop(cid)

    assert (await client.delete(f"/users/alice/conversations/{cid}")).status_code == 204
    assert history.owner(cid) is None
    assert history.messages(cid) == []
    assert await main.checkpointer.aget_tuple(cfg) is None
    assert (await client.get(f"/users/alice/conversations/{cid}")).status_code == 404
    assert (await client.delete(f"/users/alice/conversations/{cid}")).status_code == 404


async def test_forget_waits_for_running_writes(client, monkeypatch):
    order = []

    async def write():
        await asyncio.sleep(0.05)
        order.append("write")

    async def forget(user_id):
        order.append(f"forget {user_id}")

    monkeypatch.setattr(memory, "forget", forget)
    task = asyncio.create_task(write(), name="remember:alice")
    agent._background.add(task)
    task.add_done_callback(agent._background.discard)

    assert (await client.delete("/memories/alice")).status_code == 204
    assert order == ["write", "forget alice"]


async def test_memory_forget_purges_mem0_local_copies(monkeypatch, tmp_path):
    db = SQLiteManager(str(tmp_path / "history.db"))
    db.add_history("m-alice", None, "Name is Alice", "ADD")
    db.add_history("m-bob", None, "Name is Bob", "ADD")
    db.save_messages([{"role": "user", "content": "I'm Alice"}], "user_id=alice")
    db.save_messages([{"role": "user", "content": "I'm Bob"}], "user_id=bob")
    deleted = []

    async def get_all(filters, **_):
        return {"results": [{"id": "m-alice"}] if filters == {"user_id": "alice"} else []}

    async def delete_all(user_id):
        deleted.append(user_id)

    fake = SimpleNamespace(get_all=get_all, delete_all=delete_all, db=db)
    monkeypatch.setattr(memory, "_memory", lambda: fake)

    await memory.forget("alice")

    assert deleted == ["alice"]
    assert db.get_history("m-alice") == []
    assert len(db.get_history("m-bob")) == 1
    assert db.get_last_messages("user_id=alice") == []
    assert len(db.get_last_messages("user_id=bob")) == 1


async def test_shutdown_waits_for_writes_then_drops_the_rest(caplog):
    done = []

    async def write(delay):
        await asyncio.sleep(delay)
        done.append(delay)

    fast = asyncio.create_task(write(0), name="remember:fast")
    slow = asyncio.create_task(write(60), name="remember:slow")
    for task in (fast, slow):
        agent._background.add(task)
        task.add_done_callback(agent._background.discard)

    with caplog.at_level(logging.WARNING):
        await main.finish_writes(timeout=0.1)
    await asyncio.sleep(0)  # let the cancellation land

    assert done == [0]
    assert slow.cancelled()
    assert "dropped 1 unfinished mem0 write(s): ['remember:slow']" in caplog.text
