import re

# [source name] or [A; B]; markdown links [text](url) are left alone
_CITATION = re.compile(r"\[([^\[\]]+)\](?!\()")
_PREFIX = re.compile(r"^\s*(source|kaynak)\s*:\s*", re.IGNORECASE)


def _key(source: str) -> str:
    return " ".join(_PREFIX.sub("", source).split()).strip(" .").casefold()


def cite(messages: list) -> tuple[str, list[dict], list[str]]:
    """Matches the [source] citations in the last answer against passages the tool actually retrieved.

    Returns: the answer with [1], [2] markers; sources in citation order; citations that matched nothing.
    """
    # Every tool result still in the thread: these are the only passages the model could have seen
    retrieved: dict[str, dict] = {}
    for m in messages:
        for hit in getattr(m, "artifact", None) or []:
            key = _key(hit["source"])
            if key not in retrieved or hit["score"] > retrieved[key]["score"]:
                retrieved[key] = hit

    sources: list[dict] = []
    numbers: dict[str, int] = {}
    unverified: list[str] = []

    def replace(match: re.Match) -> str:
        marks = []
        for part in match.group(1).split(";"):
            hit = retrieved.get(_key(part))
            if hit is None:
                unverified.append(part.strip())
                marks.append("[?]")
                continue
            if hit["doc_id"] not in numbers:
                numbers[hit["doc_id"]] = len(sources) + 1
                sources.append({**hit, "n": numbers[hit["doc_id"]]})
            marks.append(f"[{numbers[hit['doc_id']]}]")
        return "".join(marks)

    return _CITATION.sub(replace, messages[-1].content), sources, unverified

