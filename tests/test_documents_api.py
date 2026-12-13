import httpx
import pytest

from app import config, vectorstore
from app.main import app


@pytest.fixture
async def api(qdrant, monkeypatch):
    monkeypatch.setattr(config, "INGEST_KEY", "secret")
    # No lifespan: the qdrant fixture already set up the store, and these endpoints need nothing else
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def test_delete_document_endpoint(api):
    await vectorstore.add_document("Parking is free for employees.", "parking.md", {})
    doc_id = vectorstore._id("parking.md")
    url = f"/documents/{doc_id}"

    assert (await api.delete(url)).status_code == 401
    assert (await api.delete(url, headers={"Authorization": "Bearer wrong"})).status_code == 401
    auth = {"Authorization": "Bearer secret"}
    assert (await api.delete(url, headers=auth)).status_code == 204
    assert (await api.get(url)).status_code == 404
    assert await vectorstore.search("parking") == []
    assert (await api.delete(url, headers=auth)).status_code == 404


async def test_search_endpoint_source_filter(api):
    from app import vectorstore

    await vectorstore.add_document("Vacation days are twenty per year.", "leave.md", {})
    await vectorstore.add_document("Vacation travel needs approval.", "travel.md", {})
    both = (await api.get("/search", params={"q": "vacation"})).json()
    assert {h["source"] for h in both} == {"leave.md", "travel.md"}
    only = (await api.get("/search", params={"q": "vacation", "source": "travel.md"})).json()
    assert {h["source"] for h in only} == {"travel.md"}
    assert (await api.get("/search", params={"q": "vacation", "k": 50})).status_code == 422


async def test_search_docs_tool_passes_source_filter(qdrant):
    from app import vectorstore
    from app.agent import search_docs

    await vectorstore.add_document("Vacation days are twenty per year.", "leave.md", {})
    await vectorstore.add_document("Vacation travel needs approval.", "travel.md", {})
    msg = await search_docs.ainvoke(
        {"type": "tool_call", "id": "1", "name": "search_docs", "args": {"query": "vacation", "sources": ["leave.md"]}}
    )
    assert {h["source"] for h in msg.artifact} == {"leave.md"}
