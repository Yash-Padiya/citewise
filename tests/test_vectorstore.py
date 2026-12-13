import json

import httpx
import pytest
from qdrant_client import AsyncQdrantClient, models

from app import config, llm, vectorstore
from app.chunking import chunk_spans


async def test_add_and_search(qdrant):
    text = "Employees get 20 vacation days per year. Remote work is allowed two days a week."
    assert await vectorstore.add_document(text, "leave.md", {"title": "Leave"}) >= 1
    hits = await vectorstore.search("vacation days", k=1)
    assert hits[0]["source"] == "leave.md"
    assert text[hits[0]["start"] : hits[0]["end"]] == hits[0]["text"]
    assert hits[0]["chunk"] == 0
    doc = await vectorstore.get_document(hits[0]["doc_id"])
    assert doc["text"] == text


def sentences(n: int) -> str:
    # ~100-character sentences: a few of them fill a chunk
    return " ".join(
        f"Sentence {i} of the policy text is padded out to roughly one hundred characters long." for i in range(n)
    )


async def chunk_count(client, source: str) -> int:
    doc_filter = models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))])
    return (await client.count(config.COLLECTION, count_filter=doc_filter)).count


async def test_reingest_drops_stale_chunks(qdrant):
    old = sentences(40) + " The old travel limit was 90 euros per night."
    assert await vectorstore.add_document(old, "travel.md", {}) > 2
    new = "The travel limit is 120 euros per night."
    assert await vectorstore.add_document(new, "travel.md", {}) == 1
    assert await chunk_count(qdrant, "travel.md") == 1
    hits = await vectorstore.search("old travel limit 90 euros", k=5)
    assert [h["text"] for h in hits] == [new]


async def test_embeddings_are_batched(qdrant, fake_embed, monkeypatch):
    monkeypatch.setattr(config, "EMBED_BATCH", 2)
    text = sentences(40)
    n = len(chunk_spans(text))
    assert n > 4
    await vectorstore.add_document(text, "long.md", {})
    assert [len(b) for b in fake_embed] == [2] * (n // 2) + [1] * (n % 2)
    assert await chunk_count(qdrant, "long.md") == n


def test_tokens_fold_turkish_case_and_diacritics():
    assert vectorstore._tokens("İZİN Şirket ılık KIRMIZI") == ["izin", "sirket", "ilik", "kirmizi"]
    assert vectorstore._tokens("izin şirket") == vectorstore._tokens("IZIN SIRKET")
    doc, query = vectorstore.sparse_vector("Form A-38 form"), vectorstore.sparse_vector("form a-38", query=True)
    assert sorted(doc.indices) == sorted(query.indices)
    assert sorted(doc.values) == [1.0, 1.0, pytest.approx(2.2 * 2 / 3.2)]  # "form" twice: saturated, not doubled
    assert query.values == [1.0, 1.0, 1.0]


async def test_lexical_only_match_is_found(qdrant, monkeypatch):
    # Dense vectors that point away from the right chunk: only the sparse (exact word) side can find it
    target = "To expense a lost laptop, file form XK-4471 with IT."

    async def embed_documents(texts):
        return [
            [0.0, 1.0] + [0.0] * (config.EMBED_DIM - 2) if t == target else [1.0] + [0.0] * (config.EMBED_DIM - 1)
            for t in texts
        ]

    async def embed_query(text):
        return [1.0] + [0.0] * (config.EMBED_DIM - 1)

    monkeypatch.setattr(vectorstore, "embed_documents", embed_documents)
    monkeypatch.setattr(vectorstore, "embed_query", embed_query)
    for i, topic in enumerate(["vacation days", "remote work", "hotel limits", "health insurance", "onboarding"]):
        await vectorstore.add_document(f"Notes about {topic}.", f"doc{i}.md", {})
    await vectorstore.add_document(target, "it.md", {})

    dense_only = await qdrant.query_points(config.COLLECTION, query=await embed_query(""), using="dense", limit=3)
    assert "it.md" not in [p.payload["source"] for p in dense_only.points]
    hits = await vectorstore.search("XK-4471", k=1)
    assert hits[0]["source"] == "it.md"
    assert hits[0]["text"] == target


async def test_search_filters_by_source(qdrant):
    for source in ("a.md", "b.md", "c.md"):
        await vectorstore.add_document("Parking is free for employees.", source, {})
    hits = await vectorstore.search("parking", k=5, sources=["b.md", "c.md"])
    assert sorted(h["source"] for h in hits) == ["b.md", "c.md"]
    assert len(await vectorstore.search("parking", k=5, sources=None)) == 3


async def test_delete_document(qdrant):
    await vectorstore.add_document(sentences(20), "gone.md", {})
    await vectorstore.add_document("Kept document about parking.", "kept.md", {})
    doc_id = vectorstore._id("gone.md")
    assert await vectorstore.delete_document(doc_id) is True
    assert await vectorstore.get_document(doc_id) is None
    assert await chunk_count(qdrant, "gone.md") == 0
    assert await chunk_count(qdrant, "kept.md") == 1
    assert await vectorstore.delete_document(doc_id) is False


async def test_setup_rejects_old_schema(monkeypatch):
    client = AsyncQdrantClient(location=":memory:")
    monkeypatch.setattr(vectorstore, "client", client)
    await client.create_collection(config.COLLECTION, vectors_config=models.VectorParams(size=4, distance="Cosine"))
    with pytest.raises(SystemExit, match="re-ingest|Re-ingest"):
        await vectorstore.setup()
    await client.close()


async def test_setup_is_idempotent(qdrant):
    await vectorstore.setup()


def gateway(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="http://gateway:4000", transport=httpx.MockTransport(handler))


async def test_rerank_reorders_candidates(qdrant, monkeypatch):
    for i in range(10):
        await vectorstore.add_document(f"Laptop policy note number {i}.", f"n{i}.md", {})
    fused = await vectorstore.search("laptop policy", k=8)  # reranker off: the fused order
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        # Pretend the reranker likes the last candidate best, then the first
        results = [{"index": 7, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]
        return httpx.Response(200, json={"results": results})

    monkeypatch.setattr(config, "RERANK_MODEL", "rerank")
    monkeypatch.setattr(llm, "_http", gateway(handler))
    hits = await vectorstore.search("laptop policy", k=2)

    [request] = requests
    body = json.loads(request.content)
    assert request.url.path == "/rerank"
    assert body == {
        "model": "rerank",
        "query": "laptop policy",
        "documents": [h["text"] for h in fused],  # k * RERANK_CANDIDATES = 8 candidates
        "top_n": 2,
    }
    assert [(h["source"], h["score"]) for h in hits] == [(fused[7]["source"], 0.9), (fused[0]["source"], 0.2)]


async def test_rerank_fails_open(qdrant, monkeypatch):
    for i in range(3):
        await vectorstore.add_document(f"Laptop policy note number {i}.", f"n{i}.md", {})
    expected = await vectorstore.search("laptop policy", k=2)
    monkeypatch.setattr(config, "RERANK_MODEL", "rerank")
    monkeypatch.setattr(llm, "_http", gateway(lambda request: httpx.Response(500, text="boom")))
    assert await vectorstore.search("laptop policy", k=2) == expected
