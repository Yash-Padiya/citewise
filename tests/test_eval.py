import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts import eval as ev

ROOT = Path(__file__).resolve().parent.parent


def test_retrieval_scores():
    assert ev.retrieval_scores(["b.md", "a.md", "c.md"], ["a.md"]) == {"hit": True, "rr": 0.5, "recall": 1.0}
    assert ev.retrieval_scores(["b.md"], ["a.md"]) == {"hit": False, "rr": 0.0, "recall": 0.0}
    # two documents expected, one found; a parent-folder prefix and a chunk fragment still match
    assert ev.retrieval_scores(["x.md", "sample/A.md#2"], ["a.md", "c.md"]) == {"hit": True, "rr": 0.5, "recall": 0.5}
    assert not ev.same_source("ba.md", "a.md")


def test_fact_found():
    assert ev.fact_found("New employees get 22 days.", "22")
    assert not ev.fact_found("They get 220 days.", "22")
    assert ev.fact_found("The budget is $1,500 per year.", "1500")
    assert ev.fact_found("Bütçe yılda 1.500 dolar.", "1500")
    assert ev.fact_found("Vesting takes twelve months, i.e. 12 MONTHS.", "1 year|12 months")
    assert ev.fact_found("İki SAAT içinde bildirin.", "saat")
    assert ev.fact_found("İzin günleri", "izin")
    assert ev.fact_found("Take 2.5 days.", "2.5")  # decimals are not thousands separators


def test_citation_scores():
    assert ev.citation_scores(["a.md", "a.md#3", "b.md"], ["a.md", "c.md"]) == (0.5, 0.5)
    assert ev.citation_scores([], ["a.md"]) == (None, 0.0)


def test_gate_scores():
    # (expected relevant, gate said relevant): one off-topic let through, one on-topic blocked
    pairs = [(True, True), (True, False), (False, False), (False, True), (False, False)]
    assert ev.gate_scores(pairs) == {"gate_accuracy": 0.6, "offtopic_precision": 2 / 3, "offtopic_recall": 2 / 3}
    assert ev.gate_scores([(True, True)])["offtopic_precision"] is None


def test_percentile():
    assert ev.percentile([], 50) is None
    assert ev.percentile([3.0], 95) == 3.0
    assert ev.percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5
    assert ev.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)


def test_summarize_counts_blocked_on_topic_as_misses():
    item = {"id": "q", "question": "?", "relevant": True, "sources": ["a.md"], "answer_contains": ["22"]}
    good = ev.score_answer(
        item, {"answer": "22 [1]", "sources": [{"source": "a.md"}], "unverified": [], "relevant": True}, 1
    )
    blocked = ev.score_answer(item, {"answer": "Off topic.", "sources": [], "unverified": [], "relevant": False}, 3)
    results = [
        {"relevant": True, "retrieval": {"hit": True, "rr": 1.0, "recall": 1.0}, "answer": good, "error": None},
        {"relevant": True, "retrieval": {"hit": False, "rr": 0.0, "recall": 0.0}, "answer": blocked, "error": None},
    ]
    s = ev.summarize(results)
    assert s["retrieval"] == {"n": 2, "hit_rate": 0.5, "mrr": 0.5, "recall": 0.5}
    a = s["answers"]
    assert (a["gate_accuracy"], a["fact_recall"], a["citation_precision"], a["citation_recall"]) == (0.5, 0.5, 1, 0.5)
    assert a["unverified_rate"] == 0 and a["latency_p50"] == 2
    assert ev.summarize([{"relevant": False, "retrieval": None, "answer": None, "error": "x"}])["answers"] is None


def write(tmp_path, *lines) -> Path:
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(x) if isinstance(x, dict) else x for x in lines), encoding="utf-8")
    return path


def test_load_golden_defaults_and_errors(tmp_path):
    items = ev.load_golden(
        write(
            tmp_path,
            {"id": "a", "question": "q?", "sources": ["a.md"]},
            "",
            {"id": "b", "question": "hi", "relevant": False},
        )
    )
    assert items[0]["relevant"] is True and items[0]["answer_contains"] == []
    assert items[1]["sources"] == []
    bad = [
        ("{nope", "invalid JSON"),
        ({"id": "a", "question": "q"}, "needs 'sources'"),
        ({"id": "a", "question": "q", "sources": "a.md"}, "list of non-empty strings"),
        ({"id": "a", "question": "q", "relevant": "yes", "sources": ["a.md"]}, "true or false"),
        ({"id": "a", "question": "q", "relevant": False, "sources": ["a.md"]}, "off-topic"),
        ({"id": "", "question": "q", "sources": ["a.md"]}, "'id'"),
    ]
    for line, message in bad:
        with pytest.raises(ValueError, match=message):
            ev.load_golden(write(tmp_path, line))
    with pytest.raises(ValueError, match=r"golden.jsonl:2: duplicate id 'a'"):
        ev.load_golden(
            write(
                tmp_path,
                {"id": "a", "question": "q", "sources": ["a.md"]},
                {"id": "a", "question": "r", "sources": ["a.md"]},
            )
        )
    with pytest.raises(ValueError, match="no questions"):
        ev.load_golden(write(tmp_path, ""))


def test_bundled_golden_set_matches_sample_documents():
    items = ev.load_golden(ROOT / "data/eval/sample.jsonl")
    docs = {p.name for p in (ROOT / "data/sample").glob("*.md")}
    cited = {s for item in items for s in item["sources"]}
    assert cited <= docs, cited - docs
    assert cited == docs  # every document is covered
    assert sum(not item["relevant"] for item in items) >= 5


# ---------- CLI against a fake API ----------

GOLDEN = [
    {
        "id": "vacation",
        "question": "How many vacation days?",
        "sources": ["leave-policy.md"],
        "answer_contains": ["22"],
    },
    {"id": "hotel", "question": "Hotel limit abroad?", "sources": ["travel.md"], "answer_contains": ["240", "180"]},
    {"id": "hello", "question": "Hello!", "relevant": False},
]
SEARCH = {
    "How many vacation days?": ["leave-policy.md", "benefits.md"],
    "Hotel limit abroad?": ["benefits.md", "travel.md"],
}
ASK = {
    "How many vacation days?": {
        "answer": "You get 22 days [1].",
        "sources": [{"source": "leave-policy.md", "n": 1, "text": "…"}],
        "unverified": [],
        "relevant": True,
    },
    "Hotel limit abroad?": {
        "answer": "Up to $240 per night [1][?].",
        "sources": [{"source": "travel.md", "n": 1}],
        "unverified": ["made-up.md"],
        "relevant": True,
    },
    "Hello!": {"answer": "I can only help with the handbook.", "sources": [], "unverified": [], "relevant": False},
}


@pytest.fixture
def api():
    """A fake citewise API on a free port; records the /ask bodies it receives."""
    asked: list[dict] = []
    fail_ask: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, data) -> None:
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(url.query)
            k = int(query["k"][0])
            hits = [{"source": s, "text": "…", "score": 0.5} for s in SEARCH[query["q"][0]]]
            self.reply(200, hits[:k])

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked.append(body)
            if body["question"] in fail_ask:
                self.reply(502, {"detail": "Could not generate an answer"})
            else:
                self.reply(200, {**ASK[body["question"]], "thread_id": "t"})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield {"url": f"http://127.0.0.1:{server.server_port}", "asked": asked, "fail_ask": fail_ask}
    server.shutdown()
    server.server_close()


def test_cli_full_run(api, tmp_path, capsys):
    golden, out = write(tmp_path, *GOLDEN), tmp_path / "out.json"
    assert ev.main([str(golden), "--url", api["url"], "--out", str(out)]) == 0
    assert all(body == {"question": body["question"], "user_id": "eval"} for body in api["asked"])  # fresh threads

    report = json.loads(out.read_text())
    s = report["summary"]
    assert s["retrieval"] == {"n": 2, "hit_rate": 1.0, "mrr": 0.75, "recall": 1.0}
    a = s["answers"]
    assert (a["gate_accuracy"], a["offtopic_precision"], a["offtopic_recall"]) == (1.0, 1.0, 1.0)
    assert a["fact_recall"] == 0.75 and a["citation_precision"] == 1.0 and a["unverified_rate"] == 0.5
    hotel = report["results"][1]
    assert hotel["answer"]["facts"] == {"240": True, "180": False}
    assert hotel["retrieval"]["sources"] == ["benefits.md", "travel.md"]

    printed = capsys.readouterr().out
    assert "hit@4 1.00  MRR 0.75" in printed and "errors: 0" in printed
    assert "1/2" in printed and "✗" in printed


def test_cli_retrieval_only_and_thresholds(api, tmp_path, capsys):
    golden = write(tmp_path, *GOLDEN)
    assert ev.main([str(golden), "--url", api["url"], "--retrieval-only", "--k", "1", "--min-hit-rate", "0.4"]) == 0
    assert api["asked"] == []
    assert "hit@1 0.50" in capsys.readouterr().out
    assert ev.main([str(golden), "--url", api["url"], "--retrieval-only", "--k", "1", "--min-hit-rate", "0.9"]) == 3
    # a threshold on something that was not measured fails instead of passing silently
    assert ev.main([str(golden), "--url", api["url"], "--retrieval-only", "--min-fact-recall", "0.1"]) == 3


def test_cli_errors(api, tmp_path, capsys):
    golden = write(tmp_path, *GOLDEN)
    api["fail_ask"].add("Hello!")
    out = tmp_path / "out.json"
    assert ev.main([str(golden), "--url", api["url"], "--out", str(out)]) == 1
    report = json.loads(out.read_text())
    assert report["summary"]["errors"] == 1 and report["summary"]["answers"]["n"] == 2
    assert report["results"][2]["error"].startswith("HTTP 502")
    assert "ERROR HTTP 502" in capsys.readouterr().out

    assert ev.main([str(golden), "--url", "http://127.0.0.1:9"]) == 1  # nothing listens on the discard port
    assert "cannot reach" in capsys.readouterr().err
    assert ev.main([str(tmp_path / "missing.jsonl")]) == 2
    with pytest.raises(SystemExit):
        ev.main([str(golden), "--k", "50"])
