import httpx
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI

from app import config


# Chat, gate, embedding and rerank models all come from the same OpenAI-compatible gateway
def _chat(model: str) -> ChatOpenAI:
    return ChatOpenAI(model=model, base_url=config.LITELLM_URL, api_key=config.LITELLM_KEY, temperature=0)


chat = _chat(config.CHAT_MODEL)
gate_chat = _chat(config.GATE_MODEL)
_client = AsyncOpenAI(base_url=config.LITELLM_URL, api_key=config.LITELLM_KEY)
# The OpenAI SDK has no rerank call; LiteLLM serves a Cohere-style /rerank next to /embeddings
_http = httpx.AsyncClient(
    base_url=config.LITELLM_URL, headers={"Authorization": f"Bearer {config.LITELLM_KEY}"}, timeout=30
)


async def embed_documents(texts: list[str]) -> list[list[float]]:
    response = await _client.embeddings.create(model=config.EMBED_MODEL, input=texts)
    return [d.embedding for d in response.data]


async def embed_query(text: str) -> list[float]:
    return (await embed_documents([config.EMBED_QUERY_PREFIX + text]))[0]


async def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """(index into documents, relevance score) pairs, best first."""
    body = {"model": config.RERANK_MODEL, "query": query, "documents": documents, "top_n": top_n}
    response = await _http.post("rerank", json=body)
    response.raise_for_status()
    return [(r["index"], r["relevance_score"]) for r in response.json()["results"]]
