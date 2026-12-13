import asyncio
import logging
import secrets
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import msgspec
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app import agent, config, history, memory, vectorstore
from app.agent import builder, compact
from app.citations import cite

log = logging.getLogger(__name__)

NonEmpty = Annotated[str, msgspec.Meta(min_length=1)]
UserId = Annotated[str, msgspec.Meta(min_length=1, max_length=64)]
ThreadId = Annotated[str, msgspec.Meta(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]


class IngestIn(msgspec.Struct):
    text: NonEmpty
    source: NonEmpty  # the name the agent cites, e.g. a relative file path
    metadata: dict[str, str] = {}  # shown on source cards and the source page


class AskIn(msgspec.Struct):
    question: NonEmpty
    user_id: UserId = "default"  # login name: keys the conversation list and mem0 memory
    thread_id: ThreadId | None = None  # short-term conversation (checkpointer) key


async def decode[T](request: Request, type_: type[T]) -> T:
    try:
        return msgspec.json.decode(await request.body(), type=type_)
    except msgspec.DecodeError as e:  # malformed JSON and schema errors
        raise HTTPException(422, str(e)) from e


def to_json(data) -> Response:
    return Response(msgspec.json.encode(data), media_type="application/json")


def sse(event: str, data: dict) -> bytes:
    return b"event: " + event.encode() + b"\ndata: " + msgspec.json.encode(data) + b"\n\n"


class Run:
    """One answer being generated, in its own task: a client that disconnects (e.g. opens a source page) doesn't
    cancel it. Every event is kept while the answer runs, so a client can (re)attach at any time and replay it."""

    def __init__(self) -> None:
        self.events: list[bytes] = []
        self.finished = False
        self.task: asyncio.Task[dict | None]
        self._wake = asyncio.Event()

    def publish(self, event: str, data: dict) -> None:
        self.events.append(sse(event, data))
        self.finished = event in ("done", "error")
        self._wake.set()  # wakes current followers; later ones wait on a fresh Event
        self._wake = asyncio.Event()

    async def follow(self) -> AsyncIterator[bytes]:
        sent = 0
        while True:
            wake = self._wake  # taken before draining: an event published while we yield sets this one
            while sent < len(self.events):
                yield self.events[sent]
                sent += 1
            if self.finished:
                return
            await wake.wait()


def event_stream(events: AsyncIterator[bytes] | Iterable[bytes]) -> StreamingResponse:
    # X-Accel-Buffering: a reverse proxy (nginx) would otherwise buffer the whole answer
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(events, media_type="text/event-stream", headers=headers)


STATIC = Path(__file__).with_name("static")
graph = None  # compiled in lifespan with the async checkpointer
checkpointer: AsyncSqliteSaver | None = None
# ponytail: in-flight state lives in this process's memory (single uvicorn worker, single event loop); several
# workers would need a shared store and pub/sub (e.g. Redis) for runs and their events
active: dict[str, Run] = {}  # conversations whose answer is being generated
tidying: dict[str, asyncio.Task] = {}  # conversations being compacted/pruned in the background after an answer
deleting: set[str] = set()  # conversations being deleted right now: new questions get 409


async def tidy(thread_id: str) -> None:
    """After an answer, in the background: summarise a long history and drop the thread's old checkpoints.
    A new question on the same conversation waits for this first, so state never has two writers."""
    cfg = {"configurable": {"thread_id": thread_id}}
    try:
        state = await graph.aget_state(cfg)
        if update := await compact(state.values):
            cfg = await graph.aupdate_state(cfg, update, as_node="remember")
        else:
            cfg = state.config
        # Each checkpoint is a full copy of all messages and time travel is unused: keeping the latest is enough.
        # ponytail: SqliteSaver has no aprune; if a DeltaChannel state field is added this delete is no longer safe
        latest = (thread_id, cfg["configurable"]["checkpoint_id"])
        async with checkpointer.lock, checkpointer.conn.cursor() as cur:
            await cur.execute("DELETE FROM checkpoints WHERE thread_id = ? AND checkpoint_id != ?", latest)
            await cur.execute("DELETE FROM writes WHERE thread_id = ? AND checkpoint_id != ?", latest)
            await checkpointer.conn.commit()
    except Exception:
        # Nothing is lost: compaction retries next turn, unpruned checkpoints only take space
        log.exception("compact/prune failed: %s", thread_id)
    finally:
        tidying.pop(thread_id, None)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global graph, checkpointer
    config.check()
    await vectorstore.setup()
    # Thread state lives in SQLite: conversations survive a server restart
    async with AsyncSqliteSaver.from_conn_string(config.DB_PATH) as checkpointer:
        graph = builder.compile(checkpointer=checkpointer)
        yield
        # finish before the connection closes; answers first, they schedule a tidy when done
        await asyncio.gather(*(run.task for run in active.values()), return_exceptions=True)
        await asyncio.gather(*tidying.values())
    await finish_writes(timeout=10)


async def finish_writes(timeout: float) -> None:
    """Gives background mem0 writes a few seconds to finish at shutdown instead of dropping them silently."""
    if not agent._background:
        return
    _, unfinished = await asyncio.wait(set(agent._background), timeout=timeout)
    for task in unfinished:
        task.cancel()
    if unfinished:
        log.warning(
            "shutdown: dropped %d unfinished mem0 write(s): %s", len(unfinished), [t.get_name() for t in unfinished]
        )


app = FastAPI(title="citewise", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/source/{doc_id}", include_in_schema=False)
def source_page(doc_id: uuid.UUID) -> FileResponse:
    return FileResponse(STATIC / "document.html")


def require_ingest_key(request: Request) -> None:
    # Writing to (and overwriting) the knowledge base needs the key; with no key configured it stays closed
    key = request.headers.get("authorization", "").removeprefix("Bearer ").encode()
    if not config.INGEST_KEY or not secrets.compare_digest(key, config.INGEST_KEY.encode()):
        raise HTTPException(401, "Invalid ingest key")


@app.post("/ingest")
async def ingest(request: Request) -> Response:
    require_ingest_key(request)
    body = await decode(request, IngestIn)
    count = await vectorstore.add_document(body.text, body.source, body.metadata)
    return to_json({"chunks": count})


@app.get("/search")
async def search(
    q: Annotated[str, Query(min_length=1)],
    k: Annotated[int, Query(ge=1, le=20)] = 4,
    source: Annotated[list[str] | None, Query()] = None,
) -> Response:
    # Retrieval only, no LLM: for inspecting chunking and embedding quality; ?source=a.md&source=b.md filters
    return to_json(await vectorstore.search(q, k, sources=source))


FAILED = {"answer": "⚠ Could not generate an answer, please try again.", "sources": [], "unverified": []}


async def start(body: AskIn) -> Run:
    """Validates the question and starts answering it in the background; POST /ask and /ask/stream share this."""
    thread_id = body.thread_id or str(uuid.uuid4())
    # ponytail: password-less login; this only stops writing into someone else's chat by accident, it is not auth
    if await asyncio.to_thread(history.owner, thread_id) not in (None, body.user_id):
        raise HTTPException(404, "Conversation not found")
    # Different conversations run concurrently; one conversation never generates two answers at once
    if thread_id in active or thread_id in deleting:
        raise HTTPException(409, "The previous question in this conversation is still being answered")
    run = active[thread_id] = Run()
    run.task = asyncio.create_task(answer(run, thread_id, body.question, body.user_id))
    return run


async def answer(run: Run, thread_id: str, question: str, user_id: str) -> dict | None:
    """Runs one turn and saves it to the history; publishes the outcome and returns it (None on failure)."""
    result = None
    run.publish("status", {"stage": "start", "thread_id": thread_id})
    try:
        if pending := tidying.get(thread_id):
            await pending  # don't read state before the previous turn's compaction finishes
        await asyncio.to_thread(history.start, thread_id, user_id, question)
        try:
            state = await generate(run, thread_id, {"messages": [("user", question)], "user_id": user_id})
        except Exception:
            log.exception("answer failed: %s", thread_id)
            await asyncio.to_thread(history.finish, thread_id, FAILED)
            return None
        text, sources, unverified = cite(state["messages"])
        reply = {"answer": text, "sources": sources, "unverified": unverified}
        await asyncio.to_thread(history.finish, thread_id, reply)
        result = {**reply, "thread_id": thread_id, "relevant": state["relevant"]}
        return result
    finally:
        del active[thread_id]  # before publishing: a client that reloads the list on `done` sees it finished
        if result:
            tidying[thread_id] = asyncio.create_task(tidy(thread_id))
            run.publish("done", result)
        else:  # also on cancellation or a history error: followers must never wait forever
            run.publish("error", {"detail": "Could not generate an answer"})


async def generate(run: Run, thread_id: str, inputs: dict) -> dict:
    """Runs the graph, publishing the search queries and the agent's answer as it is written; returns the state."""
    cfg = {"configurable": {"thread_id": thread_id}}
    async for mode, chunk in graph.astream(inputs, cfg, stream_mode=["messages", "updates"]):
        if mode == "messages":
            message, meta = chunk
            # Only the agent node's LLM: the gate's JSON and tool results are not part of the answer
            if meta.get("langgraph_node") == "agent" and isinstance(message, AIMessage) and message.text:
                run.publish("token", {"text": str(message.text)})
        elif (update := chunk.get("agent")) and (calls := update["messages"][-1].tool_calls):
            run.publish("reset", {})  # text written before a tool call is not the answer
            for call in calls:
                run.publish("status", {"stage": "search", "query": str(call["args"].get("query", ""))})
    return (await graph.aget_state(cfg)).values


@app.post("/ask")
async def ask(request: Request) -> Response:
    run = await start(await decode(request, AskIn))
    # shield: as with the stream, a client that goes away doesn't cancel the answer
    if (result := await asyncio.shield(run.task)) is None:
        raise HTTPException(502, "Could not generate an answer")
    return to_json(result)


@app.post("/ask/stream")
async def ask_stream(request: Request) -> StreamingResponse:
    run = await start(await decode(request, AskIn))
    return event_stream(run.follow())


@app.get("/users/{user_id}/conversations")
async def conversations(user_id: str) -> Response:
    rows = await asyncio.to_thread(history.conversations, user_id)
    return to_json([{**row, "pending": row["id"] in active} for row in rows])


@app.get("/users/{user_id}/conversations/{conversation_id}")
async def conversation(user_id: str, conversation_id: str) -> Response:
    if await asyncio.to_thread(history.owner, conversation_id) != user_id:
        raise HTTPException(404, "Conversation not found")
    return to_json(await asyncio.to_thread(history.messages, conversation_id))


@app.get("/users/{user_id}/conversations/{conversation_id}/stream")
async def reattach(user_id: str, conversation_id: str) -> StreamingResponse:
    """Re-attaches to an answer in progress: replays its events so far, then follows it live."""
    if await asyncio.to_thread(history.owner, conversation_id) != user_id:
        raise HTTPException(404, "Conversation not found")
    if run := active.get(conversation_id):
        return event_stream(run.follow())
    # Nothing running (already finished, or the server restarted mid-answer): the stored reply is the outcome
    last = (await asyncio.to_thread(history.messages, conversation_id))[-1]
    if last.pop("role") == "assistant":
        event = sse("done", {**last, "thread_id": conversation_id})
    else:
        event = sse("error", {"detail": "The answer was interrupted, please ask again"})
    return event_stream([event])


@app.delete("/users/{user_id}/conversations/{conversation_id}", status_code=204)
async def delete_conversation(user_id: str, conversation_id: str) -> Response:
    if await asyncio.to_thread(history.owner, conversation_id) != user_id:
        raise HTTPException(404, "Conversation not found")
    if conversation_id in active or conversation_id in deleting:
        raise HTTPException(409, "This conversation is still being answered")
    deleting.add(conversation_id)  # a question arriving meanwhile gets 409 instead of racing the delete
    try:
        if pending := tidying.get(conversation_id):
            await pending  # compaction would write the thread back after the delete
        # Agent state first: if the second step fails the chat is still listed and the delete can be retried
        await checkpointer.adelete_thread(conversation_id)
        await asyncio.to_thread(history.delete, conversation_id)
    finally:
        deleting.discard(conversation_id)
    return Response(status_code=204)


@app.get("/users/{user_id}/conversations/{conversation_id}/state")
async def thread_state(user_id: str, conversation_id: str) -> Response:
    # For watching compaction: the summary plus the messages still in agent state
    if await asyncio.to_thread(history.owner, conversation_id) != user_id:
        raise HTTPException(404, "Conversation not found")
    state = (await graph.aget_state({"configurable": {"thread_id": conversation_id}})).values
    messages = [{"role": m.type, "content": m.content} for m in state.get("messages", [])]
    return to_json({"summary": state.get("summary"), "messages": messages})


@app.get("/documents/{doc_id}")
async def document(doc_id: uuid.UUID) -> Response:
    doc = await vectorstore.get_document(str(doc_id))
    if doc is None:
        raise HTTPException(404, "Document not found")
    return to_json(doc)


@app.delete("/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: uuid.UUID, request: Request) -> Response:
    require_ingest_key(request)
    if not await vectorstore.delete_document(str(doc_id)):
        raise HTTPException(404, "Document not found")
    return Response(status_code=204)


@app.get("/memories/{user_id}")
async def memories(user_id: str) -> Response:
    return to_json(await memory.list_all(user_id))


@app.delete("/memories/{user_id}", status_code=204)
async def forget(user_id: str) -> Response:
    # A write still running for this user would bring memories back right after the delete
    writes = [t for t in agent._background if t.get_name() == f"remember:{user_id}"]
    await asyncio.gather(*writes, return_exceptions=True)
    await memory.forget(user_id)
    return Response(status_code=204)
