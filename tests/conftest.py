"""Shared test setup. Nothing here needs a running LiteLLM, Ollama or Qdrant:
Qdrant runs in-process (":memory:") and embeddings are a deterministic bag-of-words hash."""

import hashlib
import os
import re
import tempfile

# Must be set before any app module is imported (config is read at import time)
_tmp = tempfile.mkdtemp(prefix="citewise-test-")
os.environ.setdefault("LITELLM_MASTER_KEY", "test")
os.environ["DB_PATH"] = os.path.join(_tmp, "app.db")
os.environ["MEM0_DIR"] = os.path.join(_tmp, "mem0")

import pytest  # noqa: E402
from qdrant_client import AsyncQdrantClient  # noqa: E402

from app import config, vectorstore  # noqa: E402


def fake_vector(text: str) -> list[float]:
    """Hashed bag of words: texts that share words get similar vectors, so search results are meaningful."""
    vec = [0.0] * config.EMBED_DIM
    for word in re.findall(r"\w+", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % config.EMBED_DIM] += 1.0
    if not any(vec):
        vec[0] = 1.0
    return vec


@pytest.fixture
def fake_embed(monkeypatch):
    """Replaces the gateway embedding calls; returns the list of batches sent, for assertions."""
    batches: list[list[str]] = []

    async def embed_documents(texts: list[str]) -> list[list[float]]:
        batches.append(list(texts))
        return [fake_vector(t) for t in texts]

    async def embed_query(text: str) -> list[float]:
        return fake_vector(text)

    monkeypatch.setattr(vectorstore, "embed_documents", embed_documents)
    monkeypatch.setattr(vectorstore, "embed_query", embed_query)
    return batches


@pytest.fixture
async def qdrant(monkeypatch, fake_embed):
    """An empty in-process Qdrant with the app's collections, wired into app.vectorstore."""
    client = AsyncQdrantClient(location=":memory:")
    monkeypatch.setattr(vectorstore, "client", client)
    await vectorstore.setup()
    yield client
    await client.close()
