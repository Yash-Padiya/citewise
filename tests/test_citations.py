import re
from types import SimpleNamespace as M

import pytest

from app.citations import cite, passage_id


def hit(source="policies/leave-policy.md", chunk=0, score=0.5, doc_id=None, **extra) -> dict:
    return {
        "doc_id": doc_id or f"id-{source}",
        "source": source,
        "chunk": chunk,
        "metadata": {},
        "text": f"{source} chunk {chunk}",
        "start": chunk * 100,
        "end": chunk * 100 + 90,
        "score": score,
        **extra,
    }


def run(answer: str, *hits: dict):
    return cite([M(type="tool", artifact=list(hits)), M(type="ai", content=answer)])


def test_doc_level_matching_numbering_and_unverified():
    best = hit(chunk=2, score=0.8)
    answer, sources, unverified = run(
        "A [policies/leave-policy.md]. B [Source: Policies/Leave-Policy.md.]"
        " C [made-up.md; policies/leave-policy.md] [link](http://x)",
        best,
        hit(chunk=5, score=0.3),
    )
    assert answer == "A [1]. B [1] C [?][1] [link](http://x)"
    # doc-level citation falls back to the best-scoring retrieved chunk of that doc
    assert sources == [{**best, "n": 1}]
    assert unverified == ["made-up.md"]


def test_reported_bug_ordinary_brackets_are_left_alone():
    answer, sources, unverified = run(
        "Steps: [ ] backup, see [note] and [leave-policy.md]. Array a[0]", hit("leave-policy.md")
    )
    assert answer == r"Steps: [ ] backup, see [note] and [1]. Array a\[0\]"
    assert len(sources) == 1
    assert unverified == []


@pytest.mark.parametrize(
    "text", ["[ ]", "[x]", "[X]", "[note]", "[e.g.]", "[i.e.]", "[Mr. Smith]", "[v1.2]", "[^1]", "[]", "[  ]"]
)
def test_non_citations_are_untouched(text):
    assert run(f"a {text} b", hit()) == (f"a {text} b", [], [])


@pytest.mark.parametrize(
    "text, shown",
    [
        ("[made-up.md]", "made-up.md"),
        ("[Source: ghost.pdf]", "ghost.pdf"),
        ("[Kaynak: hayalet]", "hayalet"),
        ("[docs/ghost]", "docs/ghost"),
        ("[ghost#4]", "ghost#4"),
    ],
)
def test_hallucinated_citations_are_flagged(text, shown):
    assert run(f"a {text} b", hit()) == ("a [?] b", [], [shown])


def test_unverified_is_deduped_and_never_empty():
    answer, _, unverified = run("[made-up.md] [Made-Up.md.] [Source: ; made-up.md] [Source:] [a.md; ]", hit())
    assert answer == "[?] [?] [?] [Source:] [?]"
    assert unverified == ["made-up.md", "a.md"]


def test_literal_markers_are_escaped():
    # The frontend links [n] and flags [?]; model-written ones must not be mistaken for ours
    answer, sources, _ = run("See [3] and [?], cited [leave.md#0].", hit("leave.md"))
    assert answer == r"See \[3\] and \[?\], cited [1]."
    assert [s["n"] for s in sources] == [1]


def test_code_is_never_rewritten():
    text = (
        "Use `a[0]` or ``x[made-up.md]``.\n\n"
        "```python\nitems[1] = cfg['k']  # [ghost.md]\n```\n"
        "  ~~~\n  [3] [leave.md]\n  ~~~\n"
        "After [leave.md]"
    )
    answer, sources, unverified = run(text, hit("leave.md"))
    assert answer == text.replace("After [leave.md]", "After [1]")
    assert len(sources) == 1
    assert unverified == []


def test_unclosed_fence_protects_the_rest():
    text = "Cited [leave.md].\n```\npartial[ghost.md]"
    assert run(text, hit("leave.md"))[0] == "Cited [1].\n```\npartial[ghost.md]"


def test_escaped_brackets_and_markdown_links_are_untouched():
    text = r"\[ghost.md\] and [leave.md](https://example.com/leave.md) ![img](a.png)"
    assert run(text, hit("leave.md")) == (text, [], [])


def test_chunk_citation_resolves_to_that_chunk():
    c2, c7 = hit(chunk=2, score=0.9), hit(chunk=7, score=0.4)
    answer, sources, unverified = run("X [policies/leave-policy.md#7].", c2, c7)
    assert answer == "X [1]."
    assert sources == [{**c7, "n": 1}]
    assert unverified == []


def test_several_chunks_of_one_doc_get_their_own_numbers():
    c1, c4, other = hit(chunk=1), hit(chunk=4, score=0.9), hit("faq.md", chunk=0)
    answer, sources, _ = run(
        "A [policies/leave-policy.md#4]. B [faq.md#0]. C [policies/leave-policy.md#1]. "
        "D [policies/leave-policy.md#4]. E [policies/leave-policy.md]",
        c1,
        c4,
        other,
    )
    # the doc-level citation falls back to chunk 4 (best score), so it shares its number
    assert answer == "A [1]. B [2]. C [3]. D [1]. E [1]"
    assert [(s["source"], s["chunk"], s["n"]) for s in sources] == [
        ("policies/leave-policy.md", 4, 1),
        ("faq.md", 0, 2),
        ("policies/leave-policy.md", 1, 3),
    ]
    assert [(s["start"], s["end"]) for s in sources] == [(400, 490), (0, 90), (100, 190)]


def test_unretrieved_chunk_is_unverified():
    answer, sources, unverified = run("X [leave.md#9]. Y [leave.md#2]", hit("leave.md", chunk=2))
    assert answer == "X [?]. Y [1]"
    assert [s["chunk"] for s in sources] == [2]
    assert unverified == ["leave.md#9"]


def test_chunk_citation_tolerance():
    answer, sources, unverified = run(
        "[Kaynak: Leave.MD #3.] [source:leave.md#3] [leave.md#3; faq.md#1; ghost.md#1]",
        hit("leave.md", chunk=3),
        hit("faq.md", chunk=1),
    )
    assert answer == "[1] [1] [1][2][?]"
    assert len(sources) == 2
    assert unverified == ["ghost.md#1"]


def test_turkish_prefix_and_names():
    answer, sources, _ = run("İzin 14 gün [Kaynak: İzin Politikası.md#0].", hit("izin politikası.md"))
    assert answer == "İzin 14 gün [1]."
    assert sources[0]["source"] == "izin politikası.md"


def test_mixed_bracket_counts_as_citation_group():
    # once the model cites inside a bracket, a name that matches nothing is a bad citation, not prose
    assert run("[leave.md; HR handbook]", hit("leave.md"))[::2] == ("[1][?]", ["HR handbook"])


def test_highest_scoring_copy_of_a_chunk_wins_across_searches():
    low, high = hit(chunk=1, score=0.2), hit(chunk=1, score=0.7)
    messages = [M(type="tool", artifact=[low]), M(type="tool", artifact=[high]), M(type="ai", content="[x#1]")]
    low["source"] = high["source"] = "x"
    _, sources, _ = cite(messages)
    assert sources[0]["score"] == 0.7


def test_hits_without_chunk_still_cite_at_doc_level():
    # artifacts from before chunk ids existed only carry the document
    legacy = {k: v for k, v in hit("leave.md").items() if k != "chunk"}
    assert run("[leave.md] [leave.md#0]", legacy)[::2] == ("[1] [?]", ["leave.md#0"])


def test_extra_hit_keys_are_kept():
    _, sources, _ = run("[leave.md#0]", hit("leave.md", rerank=0.99))
    assert sources[0]["rerank"] == 0.99


def test_passage_id():
    assert passage_id(hit("leave.md", chunk=3)) == "leave.md#3"
    assert passage_id({"source": "leave.md"}) == "leave.md"


def test_messages_without_artifacts():
    answer, sources, unverified = cite([M(type="human", content="q"), M(type="ai", content="No sources [leave.md].")])
    assert (answer, sources, unverified) == ("No sources [?].", [], ["leave.md"])


async def test_tool_output_labels_passages_and_round_trips(qdrant):
    from app import vectorstore
    from app.agent import search_docs

    text = " ".join(f"Rule {i}: employees get {i} extra vacation days per year." for i in range(40))
    assert await vectorstore.add_document(text, "leave.md", {"title": "Leave"}) > 1
    call = {"type": "tool_call", "id": "1", "name": "search_docs", "args": {"query": "vacation days"}}
    tool_message = await search_docs.ainvoke(call)
    ids = re.findall(r"^Source: \[(.+)\]$", tool_message.content, re.MULTILINE)
    assert ids == [f"leave.md#{h['chunk']}" for h in tool_message.artifact]

    # The model copies the ids it was shown; each one resolves to exactly that passage
    answer, sources, unverified = cite([tool_message, M(type="ai", content=f"A [{ids[-1]}]. B [{ids[0]}].")])
    assert answer == "A [1]. B [2]."
    assert [s["chunk"] for s in sources] == [tool_message.artifact[-1]["chunk"], tool_message.artifact[0]["chunk"]]
    assert unverified == []
