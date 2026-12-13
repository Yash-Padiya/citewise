import logging
import re
import unicodedata
import uuid
import zlib
from collections import Counter

from qdrant_client import AsyncQdrantClient, models

from app import config
from app.chunking import chunk_spans
from app.llm import embed_documents, embed_query, rerank

log = logging.getLogger(__name__)

DOCUMENTS = "documents"  # full text + metadata; no vectors, read by id only
DENSE, SPARSE = "dense", "sparse"  # named vectors of each chunk: embedding + lexical (BM25-style)

client = AsyncQdrantClient(url=config.QDRANT_URL)


async def setup() -> None:
    """Run once at startup: create the collections if they are missing, refuse an incompatible one."""
    if await client.collection_exists(config.COLLECTION):
        params = (await client.get_collection(config.COLLECTION)).config.params
        dense = params.vectors.get(DENSE) if isinstance(params.vectors, dict) else None
        if dense is None or SPARSE not in (params.sparse_vectors or {}) or dense.size != config.EMBED_DIM:
            # Older versions stored one unnamed dense vector; re-embedding needs the source files, so no migration
            raise SystemExit(
                f"Qdrant collection {config.COLLECTION!r} was created by an older citewise version or with another "
                f"EMBED_DIM (expected named vectors {DENSE!r} of size {config.EMBED_DIM} and {SPARSE!r}). Re-ingest: "
                "`docker compose down -v` to start empty, or set COLLECTION to a new name, then run scripts.ingest."
            )
    else:
        await client.create_collection(
            config.COLLECTION,
            vectors_config={DENSE: models.VectorParams(size=config.EMBED_DIM, distance=models.Distance.COSINE)},
            # Chunks store term frequencies; Qdrant applies IDF over the collection at query time
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
    for field in ("doc_id", "source"):  # filtered deletes and source filters; creating an existing index is a no-op
        await client.create_payload_index(config.COLLECTION, field, models.PayloadSchemaType.KEYWORD)
    if not await client.collection_exists(DOCUMENTS):
        await client.create_collection(DOCUMENTS, vectors_config={})


def _id(key: str) -> str:
    # Deterministic ids: re-ingesting the same source overwrites instead of duplicating
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


_WORD = re.compile(r"\w+")
_K1 = 1.2  # BM25 term-frequency saturation: the 2nd occurrence of a word counts less than the 1st, the 10th barely


def _tokens(text: str) -> list[str]:
    # Fold case and diacritics: Turkish I/ı/İ/i don't round-trip through casefold() ("İ" becomes "i" + a combining
    # dot that \w would split on), and people often type "sirket" for "şirket"
    folded = unicodedata.normalize("NFKD", text.casefold()).replace("ı", "i")
    return _WORD.findall("".join(c for c in folded if not unicodedata.combining(c)))


# ponytail: no stemming, so Turkish suffixes ("izin" vs "izinleri") don't match lexically; the dense vector covers that
def sparse_vector(text: str, query: bool = False) -> models.SparseVector:
    """Hashed bag of words. Documents get saturated term frequencies (BM25 with b=0: chunks are of similar length),
    queries 1 per distinct word; Qdrant multiplies by IDF, so rare terms like form numbers dominate."""
    counts = Counter(zlib.crc32(t.encode()) for t in _tokens(text))
    values = [1.0 if query else tf * (_K1 + 1) / (tf + _K1) for tf in counts.values()]
    return models.SparseVector(indices=list(counts), values=values)


def _doc_filter(doc_id: str, *extra: models.Condition) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)), *extra])


async def add_document(text: str, source: str, metadata: dict[str, str]) -> int:
    doc_id = _id(source)
    spans = chunk_spans(text)
    texts = [text[start:end] for start, end in spans]
    vectors: list[list[float]] = []
    for i in range(0, len(texts), config.EMBED_BATCH):  # one huge request can hit gateway/provider limits
        vectors += await embed_documents(texts[i : i + config.EMBED_BATCH])
    chunks = [
        models.PointStruct(
            id=_id(f"{source}#{i}"),
            vector={DENSE: vector, SPARSE: sparse_vector(chunk)},
            payload={
                "doc_id": doc_id,
                "source": source,
                "chunk": i,  # position in the document; chunk-level citations use "<source>#<chunk>"
                "metadata": metadata,
                "text": chunk,
                "start": start,  # offsets in the full text → highlighted on the source page
                "end": end,
            },
        )
        for i, (chunk, (start, end), vector) in enumerate(zip(texts, spans, vectors, strict=True))
    ]
    # Everything is embedded before Qdrant is touched, so a failed embedding call leaves the old version intact
    for i in range(0, len(chunks), config.EMBED_BATCH):
        await client.upsert(config.COLLECTION, points=chunks[i : i + config.EMBED_BATCH])
    # Same ids overwrite chunks #0..#n-1; drop the old version's extra chunks so outdated text stops matching.
    # Deleting after the upsert (not before) keeps the source searchable during re-ingestion.
    stale = models.FieldCondition(key="chunk", range=models.Range(gte=len(chunks)))
    await client.delete(config.COLLECTION, points_selector=models.FilterSelector(filter=_doc_filter(doc_id, stale)))
    document = {"source": source, "metadata": metadata, "text": text}
    await client.upsert(DOCUMENTS, points=[models.PointStruct(id=doc_id, vector={}, payload=document)])
    return len(chunks)


async def get_document(doc_id: str) -> dict | None:
    points = await client.retrieve(DOCUMENTS, [doc_id])
    return points[0].payload if points else None


async def delete_document(doc_id: str) -> bool:
    """Removes a source's chunks and full text; False if there was no such document."""
    found = bool(await client.retrieve(DOCUMENTS, [doc_id]))
    # Chunks go even without a document record: an ingest that failed halfway can leave them behind
    await client.delete(config.COLLECTION, points_selector=models.FilterSelector(filter=_doc_filter(doc_id)))
    if found:
        await client.delete(DOCUMENTS, points_selector=models.PointIdsList(points=[doc_id]))
    return found


async def search(query: str, k: int = config.TOP_K, sources: list[str] | None = None) -> list[dict]:
    """Hybrid search: dense (meaning) and sparse (exact words) candidates fused by rank (RRF), then optionally
    reranked. `sources` restricts the search to those source names (None or empty: all sources)."""
    flt = (
        models.Filter(must=[models.FieldCondition(key="source", match=models.MatchAny(any=sources))])
        if sources
        else None
    )
    limit = k * config.RERANK_CANDIDATES if config.RERANK_MODEL else k
    depth = max(2 * limit, 20)  # RRF needs more than the final few from each list to agree on
    response = await client.query_points(
        config.COLLECTION,
        prefetch=[
            models.Prefetch(query=await embed_query(query), using=DENSE, filter=flt, limit=depth),
            models.Prefetch(query=sparse_vector(query, query=True), using=SPARSE, filter=flt, limit=depth),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
    )
    hits = [{**h.payload, "score": h.score} for h in response.points]
    if config.RERANK_MODEL and len(hits) > 1:
        try:
            ranked = await rerank(query, [h["text"] for h in hits], top_n=k)
            hits = [{**hits[i], "score": score} for i, score in ranked]
        except Exception:
            # The reranker only improves the order; search still works without it
            log.exception("rerank failed; using the fused order")
    return hits[:k]
