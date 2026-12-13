# citewise

[![CI](https://github.com/mustafacavusoglu/citewise/actions/workflows/ci.yml/badge.svg)](https://github.com/mustafacavusoglu/citewise/actions/workflows/ci.yml)

**An agentic RAG template that cites its sources — and checks them.**
Drop in any documents, ask questions in a ChatGPT-style UI, and get answers where every claim links to the exact
passage it came from. Citations that don't match a retrieved passage are flagged instead of shown as fact.

**English** · [Türkçe](README.tr.md)

![Chat with verified citations and source cards](docs/chat.jpg)

## Features

- **Agentic retrieval** — a LangGraph agent decides whether to search, with which query, and how many times.
- **Hybrid search** — dense embeddings plus a BM25-style lexical vector, fused by Qdrant, so exact terms such as form
  numbers and product names are found too; an optional reranker reorders the hits.
- **Verified, passage-level citations** — the agent cites the exact passage it used (`[leave-policy.md#3]`), and every
  citation is matched against the passages the tool actually returned in that conversation; matches become numbered
  links, citations of anything that wasn't retrieved are marked `[?]` with a warning.
- **Streaming answers** — the answer appears as the agent writes it, with the current search query shown before
  that; when it is done, the verified version with numbered citations replaces it. Generation runs on the server,
  not in the request: leave for a source page and it keeps going, come back and the page re-attaches to it.
- **Source viewer** — each citation opens the full document with the cited passage highlighted (chunks are exact
  character slices of the original, so highlighting is precise).
- **Relevance gate** — one cheap model call stops off-topic questions before search and the agent run, and decides
  whether the message is worth a (much costlier) memory write; it can be swapped for a dedicated decision model such
  as Jev or the open-source Clef (see below).
- **Two memory layers** — per-conversation history with automatic compaction (old turns are summarised in the
  background), plus long-term per-user memory with mem0 that carries across conversations. Both can be deleted.
- **Fully async, non-blocking chats** — several conversations generate in parallel; the sidebar shows pending and
  unread chats; leaving for a source page and coming back resumes where you were, even mid-answer.
- **Model-agnostic** — the app only knows two aliases, `chat` and `embedding` (plus an optional `rerank`). Swap
  providers in `litellm.yaml` (DeepSeek, OpenAI, Anthropic, Gemini, local Ollama, …) without touching code.
- **Measurable** — a golden-set evaluation script scores retrieval, the gate, answers and citations, so changes to
  chunking, models or prompts can be compared by numbers.
- **Small and readable** — about 1,000 lines of Python in `app/`, no frontend build step, `msgspec` instead of
  pydantic for the API.

## Tech stack

| Layer | Choice | Why |
| --- | --- | --- |
| Agent orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) | Explicit state graph, tool loop, async SQLite checkpointer |
| Vector database | [Qdrant](https://qdrant.tech) | Hybrid dense + sparse search with RRF fusion; also stores full documents (vector-less collection) |
| Model gateway | [LiteLLM](https://github.com/BerriAI/litellm) proxy | One OpenAI-compatible endpoint for every model; providers swap in config |
| Chat model (default) | DeepSeek (`deepseek-flash`) | Strong tool calling at low cost; replace with any LiteLLM model |
| Embeddings (default) | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) via [Ollama](https://ollama.com) | Small multilingual model that runs locally |
| Relevance gate (optional) | [Clef / Clef-flash](https://huggingface.co/Cloudflare/clef-flash) | Open-weight (Apache-2.0) decision models, Jev-compatible API |
| Long-term memory | [mem0](https://github.com/mem0ai/mem0) | Extracts and merges durable facts about each user |
| API | [FastAPI](https://fastapi.tiangolo.com) + [msgspec](https://jcristharif.com/msgspec/) | Async endpoints, fast strict validation |
| Chat history | SQLite | Zero-ops storage for conversations and checkpoints |
| UI | Plain HTML/CSS/JS + [marked](https://marked.js.org) 18 + [DOMPurify](https://github.com/cure53/DOMPurify) 3.5 | No build step, no CDN (both vendored in `app/static/vendor/`); sanitised markdown; light/dark theme |
| Tooling | [uv](https://docs.astral.sh/uv/), [ruff](https://docs.astral.sh/ruff/), Docker Compose | Reproducible env, lint/format, one-command infrastructure, optional app container |

## How it works

```mermaid
flowchart LR
    UI[Browser UI] -->|POST /ask/stream| API[FastAPI]
    API --> G{gate<br/>on topic?}
    G -->|no| R[canned reply]
    G -->|yes| M[recall<br/>mem0 facts]
    M --> A[agent<br/>chat model]
    A -->|tool call| T[search_docs]
    T -->|passages + artifact| A
    A -->|final answer| C[cite<br/>verify citations]
    C --> UI
    A -.->|remember?| W[remember<br/>mem0, background]
    R -.->|remember?| W
    T <--> Q[(Qdrant)]
    A <--> L[[LiteLLM gateway]]
    T <--> L
```

1. **Gate** — the gate model sees the last few messages and returns `{"relevant": true|false, "remember": true|false}`.
   Off-topic questions get a fixed reply and cost one small call. `remember` is true only when the message says
   something lasting about the user (name, role, team, preferences, goals).
2. **Recall** — mem0 returns what it knows about this user (name, role, preferences) for the system prompt.
3. **Agent ⇄ tools** — the agent calls `search_docs` as often as it needs. The tool sends the model each passage under
   a `Source: [leave-policy.md#3]` line (source name + chunk number) and keeps the raw hits (source, chunk, offsets,
   score) as a LangChain *artifact* on the tool message.
4. **Remember** — only if the gate said `remember`, the question and answer go to mem0 in a background task, so the
   answer isn't delayed. This also runs after the canned reply: *"Hi, I'm Ayşe from finance"* is off-topic but
   worth remembering. Pure document questions skip mem0's several LLM calls entirely.
5. **Cite** — `app/citations.py` matches each citation in the answer against the artifacts still in the thread:
   `[source#n]` must be a chunk that was retrieved; a doc-level `[source]` falls back to that document's best-scoring
   retrieved chunk. Each cited chunk gets its own number (and source card), so every marker highlights its own
   passage. Matching tolerates case, a `Source:`/`Kaynak:` prefix, a trailing dot and `[a.md#1; b.md#2]` lists.
   Brackets that look like citations (a file extension, a path, a `#n` suffix or the prefix) but match nothing are
   shown as `[?]` and listed as unverified; other bracketed text, code and checkboxes are left alone.
6. **Tidy** — after the response, a background task compacts long histories (keeps the last 2 turns verbatim,
   summarises the rest) and prunes old checkpoints. A new question on the same chat waits for it.

This verifies *that a cited passage was really retrieved*, not that each sentence is entailed by it; claim-level
checking (an NLI or LLM-judge pass) is a natural next step.

**Retrieval.** Each chunk has two vectors: a dense embedding (meaning) and a sparse lexical vector (exact words).
The sparse side needs no model: words are case- and accent-folded (`İzin`, `izin` and `IZIN` match, `sirket` finds
`şirket`), hashed to indices and weighted BM25-style, and Qdrant applies IDF over the collection. A search runs both
and fuses the two rankings with Reciprocal Rank Fusion, so `score` in the results is a rank-based fusion score (or the
reranker's relevance score), not a cosine similarity. With `RERANK_MODEL` set, the top `k × 4` fused hits go through
the gateway's `/rerank` endpoint; if that call fails, the fused order is used.

**Streaming.** `POST /ask/stream` starts the turn as a server-side task and returns server-sent events: the search
queries, the agent's answer token by token, and finally the same JSON `POST /ask` returns. The task is not tied to the
HTTP connection: if the browser goes away (a source page, a reload) the answer is still finished, saved and tidied, and
`GET /users/{user}/conversations/{id}/stream` re-attaches to it, replaying the events so far and then following live.
`POST /ask` runs the same task and only waits for the result.

## Quickstart

**Prerequisites:** Docker, [uv](https://docs.astral.sh/uv/getting-started/installation/),
[Ollama](https://ollama.com/download), and a [DeepSeek API key](https://platform.deepseek.com)
(or switch the `chat` alias to a local model, see below).

```bash
git clone https://github.com/mustafacavusoglu/citewise.git
cd citewise

ollama pull qwen3-embedding:0.6b
cp .env.example .env          # fill in LITELLM_MASTER_KEY, INGEST_KEY, DEEPSEEK_API_KEY
docker compose up -d          # Qdrant + LiteLLM, bound to 127.0.0.1
uv sync
uv run --env-file .env uvicorn app.main:app --port 8000
```

In a second terminal, index the bundled sample (a fictional company handbook) and open http://localhost:8000:

```bash
uv run --env-file .env python -m scripts.ingest data/sample
```

Try: *"How many vacation days do new employees get?"* or *"What should I do if my laptop is lost or stolen?"*

### Run the API in Docker too

```bash
docker compose --profile app up -d --build   # Qdrant + LiteLLM + the app on http://localhost:8000
docker compose --profile app logs -f app
docker compose --profile app down            # stop everything (add -v to delete all data)
```

The `app` service is opt-in (a compose profile), so plain `docker compose up -d` still starts only the
infrastructure. It is built from the `Dockerfile` (uv, `uv sync --locked --no-dev`, non-root user), reads `.env`,
reaches Qdrant and LiteLLM by service name, binds `127.0.0.1:8000` and keeps `app.db` and mem0's files in the
`app_data` volume. Ingest from the host exactly as above. Rebuild with `--build` after changing code.

Every image is pinned (`qdrant/qdrant:v1.20.0`, `ghcr.io/berriai/litellm:v1.113.4`, uv and the Python base in the
`Dockerfile`), so an update never arrives unannounced. To upgrade LiteLLM, pick a newer `vX.Y.Z` from its
[releases](https://github.com/BerriAI/litellm/releases), change the tag in `docker-compose.yml` and run
`docker compose up -d litellm`.

## Use your own documents

1. Put `.md`, `.txt`, `.pdf`, `.docx` or `.json` files in a folder and run
   `uv run --env-file .env python -m scripts.ingest <folder>`.
   The relative path becomes the source name the agent cites; the first `# heading` becomes the title.
   PDF and DOCX text is extracted by the script and stored as plain text, so highlights point into that text; the
   title comes from the document properties, else the first heading (DOCX), else the file name. PDFs without a text
   layer (scans) are skipped with a message: OCR them first.
   A `.json` file is sent as-is and can carry any metadata:
   ```json
   {"source": "contracts/acme-2026.md", "text": "…", "metadata": {"title": "Acme MSA", "signed": "2026-03-01"}}
   ```
   Re-ingesting the same `source` replaces it, including chunks the new version no longer has (ids are derived from
   the source name). To remove one, `DELETE /documents/{doc_id}` with the ingest key (`doc_id` is in `/search` results):
   ```bash
   curl -X DELETE -H "Authorization: Bearer $INGEST_KEY" http://localhost:8000/documents/<doc_id>
   ```
2. Set `KB_TOPIC` in `.env` to one line describing the documents — the gate and the system prompt use it.
3. Edit the four example questions in `app/static/index.html`.
4. To remove the sample data, delete the Qdrant volume: `docker compose down -v`.

**Swap models** — edit `litellm.yaml`, keep the aliases:

```yaml
- model_name: chat
  litellm_params:
    model: ollama_chat/qwen3:8b            # fully local; or openai/gpt-…, anthropic/claude-…, gemini/…
    api_base: http://host.docker.internal:11434
```

If you change the embedding model, set `EMBED_DIM` to its vector size, set `EMBED_QUERY_PREFIX` (empty for models
that don't use an instruction prefix), and re-ingest.

**Upgrading from an earlier version:** the chunk collection now has named dense and sparse vectors and each chunk
stores its position (`chunk`), which passage-level citations use. The API refuses to start on an old collection (or
one with a different `EMBED_DIM`) and says so. Set `COLLECTION` to a new name and re-ingest, or start empty with
`docker compose down -v`, which also deletes mem0's memories. Stored chats keep rendering; their citations stay
document-level. `.env.example` lists the new optional settings (`EMBED_BATCH`, `RERANK_MODEL`, `COLLECTION`).

## Long-term memory (mem0)

Nothing extra to install or sign up for: citewise runs the open-source `mem0ai` package in-process, not the hosted
mem0 platform, so there is no mem0 API key.

- It uses the same LiteLLM gateway (`chat` to extract facts, `embedding` to index them) and the same Qdrant server,
  where it creates a `memories` collection on first start.
- Its change log (`history.db`) and `config.json` are written to `.mem0/` in the project (`MEM0_DIR` moves them);
  telemetry is turned off.
- The chat model must support JSON output (`response_format: json_object`). DeepSeek, OpenAI and Anthropic models
  through LiteLLM and most Ollama models do.
- It is told to keep only facts about the user (name, role, preferences, goals), not document content — see
  `custom_instructions` in `app/memory.py`.
- A write happens only when the gate marks the message as worth remembering (see below). It runs in the background,
  so a new memory can take a few seconds to show up in `GET /memories/{user}`.
- `DELETE /memories/{user}` forgets a user: it deletes their memories and the copies of their recent messages that
  mem0 keeps in `history.db`. Deleting a conversation does not touch memories; they are per user, not per chat.

## Using a dedicated decision model (Jev, Clef)

The relevance gate is one small function, `gate()` in `app/agent.py`. By default it asks the `GATE_MODEL` alias for
`{"relevant": true|false, "remember": true|false}` in JSON mode, so any chat model in `litellm.yaml` works; pointing
`GATE_MODEL` at a cheaper, faster alias is the easy way to cut cost. The second answer rides on the same call and saves
a mem0 write (several LLM calls) on every message that says nothing about the user.

Decision models such as [TypeSafe's Jev](https://arize.com/blog/typesafe-jev-llm-judge/) are built for exactly this
kind of yes/no step: instead of generating text, they return a probability for each answer you define. Their APIs are
usually not OpenAI-compatible (LiteLLM reaches Jev through a
[pass-through route](https://docs.litellm.ai/docs/pass_through/typesafe)), so replace the body of `gate()` instead of
the alias:

```python
async def gate(state: State) -> dict:
    recent = [m for m in state["messages"] if m.type in ("human", "ai") and m.content][-5:]
    transcript = "\n".join(f"{m.type}: {m.content[:300]}" for m in recent)
    try:
        # your decision-model client: P(true) for each yes/no question, in one request
        scores = await decide(transcript, questions=["relevant", "remember"])
        relevant = scores["relevant"] >= 0.5  # tune the thresholds on real questions
        remember = scores["remember"] >= 0.5
    except Exception:
        log.exception("gate failed; treating the question as relevant")
        relevant, remember = True, False
    return {"relevant": relevant, "memorable": remember}
```

Keep the fail-open `except`: the gate saves cost, it is not a security control. On failure `remember` stays false: a
missed memory costs little, a write costs several calls. Nothing else in the graph changes.
Independent benchmarks of decision models are mixed, so compare latency and accuracy on your own questions first.

### Recommended open-source option: Cloudflare Clef

[Clef](https://huggingface.co/Cloudflare/clef) (27B) and [Clef-flash](https://huggingface.co/Cloudflare/clef-flash)
(9B) are open-weight decision models from Cloudflare, Apache-2.0 licensed and post-trained from Qwen3.5. They take a
state plus typed questions and return a probability for every allowed option in a single forward pass, and their API is
compatible with Jev's `POST /v1/systemone`, so the same `gate()` code works whether you call Jev or run Clef yourself.

Self-host it with SGLang (command from the model card, needs an NVIDIA GPU) or use the hosted version on
Cloudflare Workers AI:

```bash
docker run --gpus all --shm-size 32g --ipc=host -p 127.0.0.1:30000:30000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  lmsysorg/sglang:dev-clef sglang serve --model-path Cloudflare/clef-flash --host 0.0.0.0 --port 30000
```

Each gate decision is a true/false (`noul`) question, and both go in the same request:

```bash
curl http://localhost:30000/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "Cloudflare/clef-flash",
  "state": "human: Hi, I am Ayşe from finance. What is the hotel limit for business travel?",
  "questions": {
    "relevant": {"type": "noul",
      "instructions": "Could this be answered from the Northwind Labs employee handbook, or is it a follow-up to such a question?"},
    "remember": {"type": "noul",
      "instructions": "Does the last message reveal durable facts about the user: name, role, team, preferences or goals?"}}
}'
```

Read the probability of `true` for `relevant` and `remember` from `answers` and compare them with your thresholds in
`gate()`.
Which size: the gate is essentially an out-of-scope check, and in Cloudflare's own (self-reported) Decision Index run
Clef scored 97.4 on CLINC150+OOS versus 66.8 for Clef-flash. Start with Clef if accuracy matters more than latency,
and measure both on your own questions.

## Evaluation

`scripts/eval.py` scores the running app against a golden set of questions with known answers, so a change can be
judged by numbers instead of a few hand-picked questions. `data/eval/sample.jsonl` covers the bundled handbook:
28 on-topic questions over all seven documents (some need two documents, some avoid the documents' wording, five are
in Turkish) and 6 off-topic ones.

```bash
uv run --env-file .env python -m scripts.eval data/eval/sample.jsonl                    # retrieval + answers
uv run --env-file .env python -m scripts.eval data/eval/sample.jsonl --retrieval-only   # /search only, no LLM cost
uv run --env-file .env python -m scripts.eval data/eval/sample.jsonl --k 8 --out results.json
```

It prints one row per question and a summary; `--out` writes every answer, citation and score as JSON. Each question
runs in a new conversation as the user `eval` (`--user`), so the runs stay out of your own chat list and memory.

| Metric | Via | Meaning |
| --- | --- | --- |
| hit@k | `/search` | Share of questions with at least one expected document in the top k results |
| MRR | `/search` | Mean of 1/rank of the first expected document (1.0 = always first) |
| recall@k | `/search` | Share of the expected documents found in the top k (matters for two-document questions) |
| gate accuracy | `/ask` | Share of questions the gate judged correctly; off-topic precision and recall show whether it blocks real questions or lets small talk through |
| fact recall | `/ask` | Share of the `answer_contains` facts found in the answer (case-insensitive; `a\|b` accepts either) |
| citation precision / recall | `/ask` | Share of cited documents that were expected / of expected documents that were cited |
| unverified | `/ask` | Share of answers with at least one citation that matched no retrieved passage |
| latency p50 / p95 | `/ask` | End-to-end answer time |

An on-topic question that the gate blocks counts as a miss for facts and citations. Low scores don't fail the run
(exit code 1 means requests failed); for CI, `--min-hit-rate`, `--min-fact-recall` and `--min-gate-accuracy` make it
exit with 3 below a threshold.

The numbers depend on the chat and embedding models, so they are not a benchmark: use them to compare setups on the
same golden set — chunk size and `TOP_K` (`app/config.py`; re-ingest after changing chunking), another embedding model
or query prefix, a cheaper `GATE_MODEL` or a decision model in the gate, a reworded system prompt. Retrieval-only runs
are fast and free, so tune retrieval with them first. Fact matching is a plain substring check and a correct answer
phrased differently can count as a miss, so read the failing rows before trusting a drop.

For your own documents, write a JSONL file with the same fields, one question per line (`notes` is optional):

```json
{"id": "leave-1", "question": "How many vacation days do new employees get?", "relevant": true, "sources": ["leave-policy.md"], "answer_contains": ["22"]}
{"id": "off-1", "question": "Write a haiku about spring.", "relevant": false}
```

`sources` are the source names as ingested (relative paths).

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LITELLM_MASTER_KEY` | — (required) | Shared secret between the app and the gateway |
| `INGEST_KEY` | — | Bearer token for `POST /ingest` and `DELETE /documents/{id}`; empty keeps both closed |
| `DEEPSEEK_API_KEY` | — | Provider key used by `litellm.yaml` |
| `KB_TOPIC` | Northwind Labs handbook | One-line description of the knowledge base |
| `CHAT_MODEL` / `GATE_MODEL` | `chat` / `chat` | Gateway aliases for the agent and the gate |
| `EMBED_MODEL` / `EMBED_DIM` | `embedding` / `1024` | Embedding alias and vector size |
| `EMBED_QUERY_PREFIX` | Qwen3 instruction | Prepended to search queries only |
| `EMBED_BATCH` | `64` | Chunks per embeddings request while ingesting |
| `RERANK_MODEL` | — (off) | Gateway alias of a reranker (example in `litellm.yaml`) |
| `COLLECTION` | `docs` | Qdrant collection for chunks |
| `LITELLM_URL` / `QDRANT_URL` | `localhost:4000` / `localhost:6333` | Service locations |
| `DB_PATH` | `app.db` | SQLite file for chat history and checkpoints |
| `MEM0_DIR` | `.mem0` | mem0's local history database and config file |

Chunk size, top-k and compaction thresholds are constants in `app/config.py`.

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/ask` | `{question, user_id, thread_id?}` → `{answer, sources, unverified, thread_id, relevant}`; `409` if that chat is already answering |
| `POST` | `/ask/stream` | Same body; `text/event-stream` of the events below, ending with `done` or `error`; same `404`/`409` |
| `POST` | `/ingest` | `{text, source, metadata?}` with `Authorization: Bearer $INGEST_KEY` → `{chunks}` |
| `GET` | `/search?q=&k=&source=` | Retrieval only (hybrid, reranked if enabled), no LLM — useful for tuning chunking; `source` (repeatable) filters by document |
| `GET` | `/documents/{doc_id}` | Full text and metadata of a source |
| `DELETE` | `/documents/{doc_id}` | Removes a source (chunks and full text), same Bearer key as `/ingest` → `204`; `404` if unknown |
| `GET` | `/users/{user}/conversations` | Conversation list (`pending` while answering) |
| `GET` | `/users/{user}/conversations/{id}` | Messages with their sources |
| `GET` | `/users/{user}/conversations/{id}/stream` | Re-attach: replays the answer in progress, then follows it; if none is running, sends the stored reply as `done` |
| `GET` | `/users/{user}/conversations/{id}/state` | Agent-side state: compaction summary and kept messages |
| `DELETE` | `/users/{user}/conversations/{id}` | Deletes a conversation: history and agent state (`204`; `404` if not that user's, `409` while answering) |
| `GET` | `/memories/{user}` | What mem0 remembers about a user |
| `DELETE` | `/memories/{user}` | Forgets a user: deletes their mem0 memories (`204`) |

Stream events (`event: <name>` and a JSON `data:` line):

| Event | Data | Meaning |
| --- | --- | --- |
| `status` | `{stage: "start", thread_id}` or `{stage: "search", query}` | Turn started; the agent is searching |
| `token` | `{text}` | Next piece of the agent's answer (the gate and compaction are not streamed) |
| `reset` | `{}` | The agent called a tool: drop the text streamed so far, it was not the answer |
| `done` | as `POST /ask` | Final answer; replaces the streamed text, whose `[source]` brackets are not yet checked |
| `error` | `{detail}` | The answer could not be generated |

## Project structure

```
app/
  main.py         FastAPI app, lifespan, endpoints, background compaction/pruning
  agent.py        LangGraph graph: gate → recall → agent ⇄ tools → remember; prompts; compaction
  citations.py    citation matching and numbering
  chunking.py     sentence-based chunking with character offsets
  vectorstore.py  Qdrant: hybrid (dense + sparse) chunk search, optional rerank, full documents
  memory.py       mem0 long-term memory on the same gateway and Qdrant
  llm.py          chat, embedding and rerank clients for the gateway
  history.py      SQLite chat history for the UI
  config.py       settings from environment variables
  static/         chat page, source page, shared theme; vendor/ holds marked and DOMPurify
scripts/ingest.py index a folder (.md, .txt, .pdf, .docx, .json) through POST /ingest
scripts/eval.py   score retrieval and answers against a golden set
data/sample/      fictional employee handbook used by the demo
data/eval/        golden questions for the sample handbook
litellm.yaml      model aliases → providers
docker-compose.yml Qdrant + LiteLLM (+ the app with --profile app)
Dockerfile        the app image (uv, non-root)
tests/            pytest suite (no external services)
```

## Development

```bash
uv run pytest                      # no LiteLLM/Ollama/Qdrant needed
uvx ruff check . && uvx ruff format --check .
```

The tests run Qdrant in-process (`:memory:`) with hashed bag-of-words embeddings and fake chat models, and cover
chunking, citations, hybrid search, ingestion (including PDF/DOCX), the gate's routing, streaming and re-attach, and
the delete endpoints. GitHub Actions (`.github/workflows/ci.yml`) runs ruff, the tests and a Docker build on every push.

## Limitations

- **Login is not authentication.** The username only separates chat lists and memory; anyone who knows a name can
  read and delete that user's chats and memories. Put real auth in front before exposing it beyond localhost.
- **Single process.** In-flight state (answers being generated with their stream events, background tasks) lives in
  memory; run one uvicorn worker.
- At shutdown, background mem0 writes get 10 seconds to finish; whatever is still running then is dropped (and
  logged), and a crash loses them too. A job queue (arq, Celery) would make them durable.
- Code blocks are skipped when checking citations only if they are fenced (` ``` `/`~~~`) or inline; 4-space indented
  code is checked like text.
- The regex sentence splitter can break on abbreviations ("Dr. Smith"); swap in pysbd/nltk if that matters.
- Lexical matching has no stemming: inflected forms (Turkish suffixes, English plurals) only match via the dense vector.
- PDF extraction is text-only: no OCR, and multi-column layouts or tables can come out in a jumbled order.
- Reasoning models may reject a forced `tool_choice`, so the gate uses JSON mode.

## License

[MIT](LICENSE)
