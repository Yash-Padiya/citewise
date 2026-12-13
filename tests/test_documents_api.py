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
