"""Index a folder of documents into the running API via POST /ingest.

Usage:
    uv run --env-file .env python -m scripts.ingest data/sample \\
        [--url http://localhost:8000] [--glob "**/*"] [--key KEY]

.md/.markdown/.txt files are sent as text; .pdf/.docx text is extracted here and
sent the same way (the server stores the extracted text, so highlights point into
it); .json files must already be an ingest body ({"text", "source", "metadata"?}).
The API requires a Bearer key: pass --key or set INGEST_KEY (the .env file above
provides it).
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import docx
from docx.table import Table
from pypdf import PdfReader

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
_H1 = re.compile(r"^# +(.+?)\s*$", re.MULTILINE)


def title_of(text: str, stem: str) -> str:
    """First Markdown '# ' heading, else the file stem."""
    m = _H1.search(text)
    return m.group(1) if m else stem


class Skip(Exception):
    """A supported file that has nothing to index; reported, but not counted as a failure."""


# ponytail: plain text only; layout (columns, tables in PDFs), images and scanned pages are lost or skipped
def pdf_text(path: Path) -> tuple[str, str | None]:
    reader = PdfReader(path)
    text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return text, reader.metadata.title if reader.metadata else None


def docx_text(path: Path) -> tuple[str, str | None]:
    document = docx.Document(str(path))
    blocks, heading = [], None
    for block in document.iter_inner_content():  # paragraphs and tables in document order
        if isinstance(block, Table):
            blocks += [" | ".join(cell.text for cell in row.cells) for row in block.rows]
        elif block.text.strip():
            blocks.append(block.text)
            style = block.style.name if block.style else ""
            if heading is None and (style == "Title" or style.startswith("Heading")):
                heading = block.text.strip()
    return "\n\n".join(blocks), document.core_properties.title or heading


EXTRACTORS = {".pdf": pdf_text, ".docx": docx_text}


def build_body(path: Path, root: Path) -> dict | None:
    """Ingest body for one file; None if the file is empty or not a supported type, Skip if no text can be extracted."""
    suffix = path.suffix.lower()
    source = path.relative_to(root).as_posix()
    if suffix in EXTRACTORS:
        try:
            text, title = EXTRACTORS[suffix](path)
        except Exception as e:  # pypdf and python-docx raise their own error types for damaged/encrypted files
            raise ValueError(f"cannot read {suffix[1:].upper()}: {e}") from e
        if not text.strip():
            raise Skip("no extractable text" + (" (scanned? run OCR on it first)" if suffix == ".pdf" else ""))
        return {"text": text, "source": source, "metadata": {"title": (title or "").strip() or path.stem}}
    if suffix not in TEXT_SUFFIXES | {".json"}:
        return None
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return None
    if suffix == ".json":
        body = json.loads(raw)
        if not isinstance(body, dict) or not {"text", "source"} <= body.keys():
            raise ValueError("JSON file needs 'text' and 'source' keys")
        return body
    return {"text": raw, "source": source, "metadata": {"title": title_of(raw, path.stem)}}


def post(url: str, key: str, body: dict) -> dict:
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    req = urllib.request.Request(f"{url}/ingest", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def main() -> int:
    ap = argparse.ArgumentParser(description="Index a folder into the running API.")
    ap.add_argument("folder", type=Path)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--glob", default="**/*")
    ap.add_argument("--key", default=os.getenv("INGEST_KEY"), help="default: $INGEST_KEY")
    args = ap.parse_args()
    if not args.key:
        print("Set INGEST_KEY (see .env.example) or pass --key", file=sys.stderr)
        return 2
    if not args.folder.is_dir():
        print(f"not a folder: {args.folder}", file=sys.stderr)
        return 2

    url = args.url.rstrip("/")
    total = failed = 0
    for path in sorted(p for p in args.folder.glob(args.glob) if p.is_file()):
        name = path.relative_to(args.folder).as_posix()
        try:
            body = build_body(path, args.folder)
            if body is None:
                continue
            chunks = post(url, args.key, body)["chunks"]
        except Skip as e:
            print(f"skip {name}: {e}")
        except urllib.error.HTTPError as e:
            if e.code == 401:
                print(f"FAIL {name}: unauthorized: INGEST_KEY does not match the server's")
            else:
                print(f"FAIL {name}: HTTP {e.code} {e.read().decode(errors='replace')}")
            failed += 1
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            print(f"FAIL {name}: {e}")
            failed += 1
        else:
            print(f"ok   {name}: {chunks} chunks")
            total += chunks
    print(f"total: {total} chunks, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
