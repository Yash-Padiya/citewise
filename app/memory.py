import asyncio
import os

os.environ.setdefault("MEM0_TELEMETRY", "False")  # mem0 sends usage telemetry by default
os.environ.setdefault("MEM0_DIR", ".mem0")  # keep its history.db/config.json in the project, not ~/.mem0

from functools import cache

from mem0 import AsyncMemory
from qdrant_client import QdrantClient

from app import config


# mem0 uses the same gateway (chat + embedding) and the same Qdrant server.
# AsyncMemory calls the sync Qdrant client through asyncio.to_thread internally.
# Built on first use, not at import: creating it connects to Qdrant (and tests import this module without one).
@cache
def _memory() -> AsyncMemory:
    gateway = {"openai_base_url": config.LITELLM_URL, "api_key": config.LITELLM_KEY}
    return AsyncMemory.from_config(
        {
            # Remember the user, not the documents: answers are already grounded in the knowledge base
            "custom_instructions": (
                "Only store durable facts about the user: name, role, team, preferences and ongoing goals. "
                "Do not store facts taken from documents or from the assistant's answers."
            ),
            "llm": {"provider": "openai", "config": {"model": config.CHAT_MODEL, **gateway}},
            "embedder": {
                "provider": "openai",
                "config": {"model": config.EMBED_MODEL, "embedding_dims": config.EMBED_DIM, **gateway},
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "client": QdrantClient(url=config.QDRANT_URL),
                    "collection_name": "memories",
                    "embedding_model_dims": config.EMBED_DIM,
                },
            },
        }
    )


async def recall(query: str, user_id: str) -> str:
    hits = (await _memory().search(query, filters={"user_id": user_id}, top_k=5))["results"]
    return "\n".join(f"- {h['memory']}" for h in hits)


async def remember(question: str, answer: str, user_id: str) -> None:
    # mem0 extracts durable facts with an LLM and merges them with what it already knows
    messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    await _memory().add(messages, user_id=user_id)


async def list_all(user_id: str) -> list[dict]:
    return (await _memory().get_all(filters={"user_id": user_id}))["results"]


async def forget(user_id: str) -> None:
    """Deletes what mem0 knows about the user: the memories in Qdrant and mem0's local copies in history.db."""
    mem = _memory()
    found = await mem.get_all(filters={"user_id": user_id}, top_k=10_000, show_expired=True)
    ids = [m["id"] for m in found["results"]]
    await mem.delete_all(user_id=user_id)
    await asyncio.to_thread(_purge_local, mem.db, ids, user_id)


def _purge_local(db, memory_ids: list[str], user_id: str) -> None:
    # delete_all only removes vectors: history.db still holds every memory's text in its change log and the user's
    # last raw messages. ponytail: uses mem0 internals (pinned in uv.lock); change-log rows of memories mem0 itself
    # merged away earlier have no user id and stay. Delete $MEM0_DIR/history.db for a full wipe (it is only a log).
    from mem0.memory.main import _build_session_scope  # private: if an upgrade renames it, forget fails, not startup

    with db._lock:
        db.connection.executemany("DELETE FROM history WHERE memory_id = ?", [(i,) for i in memory_ids])
        db.connection.execute(
            "DELETE FROM messages WHERE session_scope = ?", (_build_session_scope({"user_id": user_id}),)
        )
        db.connection.commit()
