from types import SimpleNamespace as M

from app.citations import cite


def test_matching_numbering_and_unverified():
    hit = {"doc_id": "d1", "source": "policies/leave-policy.md", "score": 0.8}
    messages = [
        M(type="tool", artifact=[hit, {**hit, "score": 0.5}]),
        M(
            type="ai",
            content="A [policies/leave-policy.md]. B [Source: Policies/Leave-Policy.md.]"
            " C [made-up.md; policies/leave-policy.md] [link](http://x)",
        ),
    ]
    answer, sources, unverified = cite(messages)
    assert answer == "A [1]. B [1] C [?][1] [link](http://x)"
    assert [(s["n"], s["score"]) for s in sources] == [(1, 0.8)]
    assert unverified == ["made-up.md"]
