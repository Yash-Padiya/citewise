"""Evaluate retrieval and answers of the running API against a golden set of questions.

Usage:
    uv run --env-file .env python -m scripts.eval data/eval/sample.jsonl \\
        [--url http://localhost:8000] [--k 4] [--retrieval-only] [--out results.json] [--user eval] \\
        [--min-hit-rate 0.9] [--min-fact-recall 0.8] [--min-gate-accuracy 0.9]

Each line of the golden file is a JSON object:
    {"id": "leave-1", "question": "...", "relevant": true, "sources": ["leave-policy.md"],
     "answer_contains": ["22", "1 year|12 months"], "notes": "..."}
"sources" are the documents a correct answer needs; "answer_contains" are facts it must state
(case-insensitive, "a|b" accepts either). Off-topic questions have "relevant": false and neither list.

Retrieval is scored through GET /search (no LLM cost); answers through POST /ask, each question in a new
conversation. Exit code: 0 done, 1 requests failed, 2 bad arguments or golden file, 3 a --min-* threshold missed.
"""

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# ---------- golden set ----------


def _problem(item) -> str | None:
    if not isinstance(item, dict):
        return "not a JSON object"
    for key in ("id", "question"):
        if not isinstance(item.get(key), str) or not item[key].strip():
            return f"'{key}' must be a non-empty string"
    if not isinstance(item.get("relevant", True), bool):
        return "'relevant' must be true or false"
    for key in ("sources", "answer_contains"):
        value = item.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
            return f"'{key}' must be a list of non-empty strings"
    if item.get("relevant", True) and not item.get("sources"):
        return "an on-topic question needs 'sources'"
    if not item.get("relevant", True) and (item.get("sources") or item.get("answer_contains")):
        return "an off-topic question takes no 'sources' or 'answer_contains'"
    return None


def load_golden(path: Path) -> list[dict]:
    """Reads and validates a JSONL golden set; raises ValueError naming the file and line."""
    items, seen = [], set()
    for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{no}: invalid JSON: {e}") from None
        problem = _problem(item)
        if problem is None and item["id"] in seen:
            problem = f"duplicate id {item['id']!r}"
        if problem:
            raise ValueError(f"{path}:{no}: {problem}")
        seen.add(item["id"])
        items.append({"relevant": True, "sources": [], "answer_contains": [], **item})
    if not items:
        raise ValueError(f"{path}: no questions")
    return items


# ---------- metrics (pure functions) ----------


def _doc(source: str) -> str:
    # Chunk-level citations may add a fragment ("a.md#3"); every metric here works on documents
    return source.split("#", 1)[0].strip().casefold()


def same_source(got: str, expected: str) -> bool:
    got, expected = _doc(got), _doc(expected)
    # Ingesting a parent folder prefixes the names ("sample/a.md"); that is still the same file
    return got == expected or got.endswith("/" + expected)


def retrieval_scores(retrieved: list[str], expected: list[str]) -> dict:
    """hit: an expected document is in the results; rr: 1/rank of the first one; recall: share of expected found."""
    ranks = [i for i, s in enumerate(retrieved, 1) if any(same_source(s, e) for e in expected)]
    found = [e for e in expected if any(same_source(s, e) for s in retrieved)]
    return {"hit": bool(ranks), "rr": 1 / ranks[0] if ranks else 0.0, "recall": len(found) / len(expected)}


_THOUSANDS = re.compile(r"(?<=\d)[,.](?=\d{3}(?!\d))")


def _normalize(text: str) -> str:
    # "İ".casefold() leaves a combining dot that would hide Turkish words; "1,500" and "1.500" both become "1500"
    text = unicodedata.normalize("NFKC", text).casefold().replace("̇", "")
    return _THOUSANDS.sub("", text)


def fact_found(answer: str, fact: str) -> bool:
    """Case-insensitive substring match; "a|b" accepts either; numbers don't match inside longer numbers."""
    text = _normalize(answer)
    for alt in (_normalize(a.strip()) for a in fact.split("|")):
        if not alt:
            continue
        pattern = re.escape(alt)
        if alt[0].isdigit():
            pattern = r"(?<!\d)" + pattern
        if alt[-1].isdigit():
            pattern += r"(?!\d)"
        if re.search(pattern, text):
            return True
    return False


def citation_scores(cited: list[str], expected: list[str]) -> tuple[float | None, float]:
    """Precision: share of cited documents that are expected (None if nothing was cited); recall: expected cited."""
    docs = {_doc(c) for c in cited}  # several passages of one document count once
    correct = [d for d in docs if any(same_source(d, e) for e in expected)]
    found = [e for e in expected if any(same_source(d, e) for d in docs)]
    return (len(correct) / len(docs) if docs else None), len(found) / len(expected)


def gate_scores(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs: (expected relevant, gate said relevant). Off-topic is the positive class: precision is the share of
    blocked questions that really were off-topic, recall the share of off-topic questions that were blocked."""
    blocked = [expected for expected, got in pairs if not got]
    offtopic = [got for expected, got in pairs if not expected]
    return {
        "gate_accuracy": _mean([expected == got for expected, got in pairs]),
        "offtopic_precision": _mean([not e for e in blocked]),
        "offtopic_recall": _mean([not g for g in offtopic]),
    }


def percentile(values: list[float], p: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not values:
        return None
    xs = sorted(values)
    i = (len(xs) - 1) * p / 100
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def _mean(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def score_answer(item: dict, reply: dict, latency: float) -> dict:
    """Scores one /ask reply against its golden item."""
    cited = [s["source"] for s in reply["sources"]]
    facts = {f: fact_found(reply["answer"], f) for f in item["answer_contains"]}
    precision, recall = citation_scores(cited, item["sources"]) if item["relevant"] else (None, None)
    return {
        "relevant": reply["relevant"],
        "gate_ok": reply["relevant"] == item["relevant"],
        "text": reply["answer"],
        "cited": cited,
        "unverified": list(reply["unverified"]),
        "facts": facts,
        "fact_recall": _mean(facts.values()),
        "citation_precision": precision,
        "citation_recall": recall,
        "latency": round(latency, 3),
    }


def summarize(results: list[dict]) -> dict:
    """Aggregates per-question results; parts that were not measured (or all failed) are None."""
    retrieved = [r["retrieval"] for r in results if r.get("retrieval")]
    answered = [(r, r["answer"]) for r in results if r.get("answer")]
    on_topic = [a for r, a in answered if r["relevant"]]
    latencies = [a["latency"] for _, a in answered]
    return {
        "questions": len(results),
        "errors": sum(bool(r.get("error")) for r in results),
        "retrieval": {
            "n": len(retrieved),
            "hit_rate": _mean(s["hit"] for s in retrieved),
            "mrr": _mean(s["rr"] for s in retrieved),
            "recall": _mean(s["recall"] for s in retrieved),
        }
        if retrieved
        else None,
        "answers": {
            "n": len(answered),
            **gate_scores([(r["relevant"], a["relevant"]) for r, a in answered]),
            # an on-topic question the gate wrongly blocked counts as missing all its facts and citations
            "fact_recall": _mean(a["fact_recall"] for a in on_topic),
            "citation_precision": _mean(a["citation_precision"] for a in on_topic),
            "citation_recall": _mean(a["citation_recall"] for a in on_topic),
            "unverified_rate": _mean(bool(a["unverified"]) for _, a in answered if a["relevant"]),
            "latency_p50": percentile(latencies, 50),
            "latency_p95": percentile(latencies, 95),
        }
        if answered
        else None,
    }


# ---------- running against the API ----------


def request_json(url: str, body: dict | None = None, timeout: float = 120) -> dict | list:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def evaluate(item: dict, url: str, k: int, user: str, retrieval_only: bool, timeout: float) -> dict:
    """Runs one question. Request and response errors are recorded; an unreachable server (URLError) propagates."""
    result = {"id": item["id"], "question": item["question"], "relevant": item["relevant"]}
    result.update(retrieval=None, answer=None, error=None)
    try:
        if item["relevant"]:
            query = urllib.parse.urlencode({"q": item["question"], "k": k})
            sources = [h["source"] for h in request_json(f"{url}/search?{query}", timeout=timeout)]
            result["retrieval"] = {"sources": sources, **retrieval_scores(sources, item["sources"])}
        if not retrieval_only:
            start = time.perf_counter()
            # No thread_id: the server starts a fresh conversation, so earlier questions can't leak in
            reply = request_json(f"{url}/ask", {"question": item["question"], "user_id": user}, timeout)
            result["answer"] = score_answer(item, reply, time.perf_counter() - start)
    except urllib.error.HTTPError as e:
        result["error"] = f"HTTP {e.code} {e.read().decode(errors='replace')[:200]}"
    except (TimeoutError, ValueError, KeyError, TypeError) as e:
        result["error"] = f"{type(e).__name__}: {e}"
    return result


HEADER = ("hit", "rr", "gate", "facts", "cite P/R", "verified", "time")
WIDTHS = (4, 5, 5, 6, 10, 9, 7)


def _mark(value) -> str:
    return "-" if value is None else ("✓" if value else "✗")


def _num(value, spec: str = ".2f") -> str:
    return "-" if value is None else format(value, spec)


def row(result: dict, width: int) -> str:
    ret, ans = result["retrieval"] or {}, result["answer"] or {}
    facts = ans.get("facts") or {}
    cells = [
        _mark(ret.get("hit")),
        _num(ret.get("rr")),
        _mark(ans.get("gate_ok")),
        f"{sum(facts.values())}/{len(facts)}" if facts else "-",
        f"{_num(ans['citation_precision'])}/{_num(ans['citation_recall'])}" if result["relevant"] and ans else "-",
        _mark(not ans["unverified"]) if ans.get("relevant") else "-",  # blocked: nothing to verify
        f"{ans['latency']:.1f}s" if ans else "-",
    ]
    line = f"{result['id']:<{width}} " + " ".join(f"{c:>{w}}" for c, w in zip(cells, WIDTHS, strict=True))
    return line + (f"  ERROR {result['error']}" if result["error"] else "")


def print_summary(summary: dict, k: int) -> None:
    if ret := summary["retrieval"]:
        print(
            f"retrieval ({ret['n']} questions): hit@{k} {_num(ret['hit_rate'])}  MRR {_num(ret['mrr'])}"
            f"  recall@{k} {_num(ret['recall'])}"
        )
    if ans := summary["answers"]:
        print(
            f"answers ({ans['n']} questions): gate accuracy {_num(ans['gate_accuracy'])}"
            f" (off-topic precision {_num(ans['offtopic_precision'])}, recall {_num(ans['offtopic_recall'])})"
        )
        print(
            f"  fact recall {_num(ans['fact_recall'])}  citation precision {_num(ans['citation_precision'])}"
            f"  recall {_num(ans['citation_recall'])}  unverified {_num(ans['unverified_rate'], '.0%')}"
            f"  latency p50 {_num(ans['latency_p50'], '.1f')}s p95 {_num(ans['latency_p95'], '.1f')}s"
        )
    print(f"errors: {summary['errors']}")


THRESHOLDS = {  # flag -> (summary part, metric)
    "min_hit_rate": ("retrieval", "hit_rate"),
    "min_fact_recall": ("answers", "fact_recall"),
    "min_gate_accuracy": ("answers", "gate_accuracy"),
}


def missed_thresholds(summary: dict, args: argparse.Namespace) -> list[str]:
    missed = []
    for flag, (part, metric) in THRESHOLDS.items():
        if (minimum := getattr(args, flag)) is None:
            continue
        value = (summary[part] or {}).get(metric)
        if value is None or value < minimum:
            missed.append(f"{metric} {_num(value)} < {minimum}")
    return missed


def _k(value: str) -> int:
    k = int(value)
    if not 1 <= k <= 20:  # the /search endpoint's limit
        raise argparse.ArgumentTypeError("must be between 1 and 20")
    return k


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate the running API against a golden set.")
    ap.add_argument("golden", type=Path, help="JSONL file, e.g. data/eval/sample.jsonl")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--k", type=_k, default=4, help="results per /search query (1-20, default 4)")
    ap.add_argument("--retrieval-only", action="store_true", help="only /search: no LLM calls")
    ap.add_argument("--out", type=Path, help="write per-question results and the summary as JSON")
    ap.add_argument("--user", default="eval", help="user_id for /ask (keeps eval chats and memory apart)")
    ap.add_argument("--timeout", type=float, default=120, help="seconds per request")
    for flag in THRESHOLDS:
        ap.add_argument("--" + flag.replace("_", "-"), type=float, metavar="X", help="exit 3 if below X")
    args = ap.parse_args(argv)
    try:
        golden = load_golden(args.golden)
    except (OSError, ValueError) as e:
        print(e, file=sys.stderr)
        return 2

    url = args.url.rstrip("/")
    width = max(len(item["id"]) for item in golden)
    print(f"{'id':<{width}} " + " ".join(f"{h:>{w}}" for h, w in zip(HEADER, WIDTHS, strict=True)))
    results = []
    for item in golden:
        try:
            result = evaluate(item, url, args.k, args.user, args.retrieval_only, args.timeout)
        except urllib.error.URLError as e:
            print(f"cannot reach {url}: {e.reason}", file=sys.stderr)
            return 1
        print(row(result, width), flush=True)
        results.append(result)

    summary = summarize(results)
    print()
    print_summary(summary, args.k)
    if args.out:
        report = {"golden": str(args.golden), "url": url, "k": args.k, "summary": summary, "results": results}
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if summary["errors"]:
        return 1
    if missed := missed_thresholds(summary, args):
        print("below threshold: " + "; ".join(missed), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
