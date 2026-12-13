from app import vectorstore


async def test_add_and_search(qdrant):
    text = "Employees get 20 vacation days per year. Remote work is allowed two days a week."
    assert await vectorstore.add_document(text, "leave.md", {"title": "Leave"}) >= 1
    hits = await vectorstore.search("vacation days", k=1)
    assert hits[0]["source"] == "leave.md"
    assert text[hits[0]["start"] : hits[0]["end"]] == hits[0]["text"]
    assert hits[0]["chunk"] == 0
    doc = await vectorstore.get_document(hits[0]["doc_id"])
    assert doc["text"] == text
