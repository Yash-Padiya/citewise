import re

# Fenced code blocks and inline code are matched first so nothing inside them is rewritten; then any [bracket]
# that is not escaped (\[) and not a markdown link [text](url)
_TOKEN = re.compile(
    r"(?P<code>^[ \t]*(`{3,}|~{3,}).*?(?:^[ \t]*\2|\Z)|(`+)[^\n]*?\3)"
    r"|(?<!\\)\[(?P<inner>[^\[\]\n]+)\](?!\()",
    re.MULTILINE | re.DOTALL,
)
_PREFIX = re.compile(r"^\s*(source|kaynak)\s*:\s*", re.IGNORECASE)
_CHUNK = re.compile(r"(.+?)\s*#\s*(\d+)")
# A chunk suffix, a path separator or a file extension (".md", not "e.g.") marks a bracket as an attempted citation
_LOOKS_CITED = re.compile(r"#\d+$|[/\\]|\w\.[a-z][a-z0-9]{1,4}$")
# Our own markers; the frontend turns exactly these into links / warnings
_MARKER = re.compile(r"\d+|\?")


def passage_id(hit: dict) -> str:
    """The id the model sees on the 'Source:' line and cites: '<source>#<chunk>'."""
    return f"{hit['source']}#{hit['chunk']}" if hit.get("chunk") is not None else hit["source"]


def _key(source: str) -> str:
    # casefold() turns Turkish "İ" into "i" + combining dot; drop the dot so "İzin" and "izin" compare equal
    return " ".join(_PREFIX.sub("", source).split()).strip(" .").casefold().replace("i\u0307", "i")


def _keep_best(index: dict, key, hit: dict) -> None:
    if key not in index or hit["score"] > index[key]["score"]:
        index[key] = hit


def cite(messages: list) -> tuple[str, list[dict], list[str]]:
    """Matches the [source#chunk] / [source] citations in the last answer against passages the tool actually retrieved.

    Returns: the answer with [1], [2] markers (one number per cited chunk); sources (hit dicts plus "n") in citation
    order; citations that look like citations but match nothing.
    """
    # Every tool result still in the thread: these are the only passages the model could have seen
    best: dict[str, dict] = {}  # source -> its best-scoring retrieved chunk, for doc-level citations
    chunks: dict[tuple[str, int], dict] = {}  # (source, chunk) -> that retrieved chunk
    for m in messages:
        for hit in getattr(m, "artifact", None) or []:
            key = _key(hit["source"])
            _keep_best(best, key, hit)
            if hit.get("chunk") is not None:
                _keep_best(chunks, (key, hit["chunk"]), hit)

    def resolve(key: str) -> dict | None:
        if key in best:  # doc-level, and also a source whose own name happens to contain "#<n>"
            return best[key]
        m = _CHUNK.fullmatch(key)
        return chunks.get((m[1], int(m[2]))) if m else None  # a chunk never retrieved does not fall back to the doc

    sources: list[dict] = []
    numbers: dict[tuple, int] = {}
    unverified: dict[str, str] = {}

    def replace(match: re.Match) -> str:
        if match["code"]:
            return match[0]
        inner = match["inner"]
        parts = [(part, key, resolve(key)) for part in inner.split(";") if (key := _key(part))]
        if not any(hit or _PREFIX.match(part) or _LOOKS_CITED.search(key) for part, key, hit in parts):
            # Ordinary bracketed text stays; a literal [3] or [?] is escaped so it can't pass for one of our markers
            return rf"\[{inner}\]" if _MARKER.fullmatch(inner) else match[0]
        marks = []
        for part, key, hit in parts:
            if hit is None:
                unverified.setdefault(key, " ".join(_PREFIX.sub("", part).split()).strip(" ."))
                marks.append("[?]")
                continue
            ident = (hit["doc_id"], hit.get("chunk"))
            if ident not in numbers:
                numbers[ident] = len(sources) + 1
                sources.append({**hit, "n": numbers[ident]})
            marks.append(f"[{numbers[ident]}]")
        return "".join(marks)

    return _TOKEN.sub(replace, messages[-1].content), sources, list(unverified.values())
