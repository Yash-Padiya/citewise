# syntax=docker/dockerfile:1
# The citewise API + UI. Optional: `docker compose --profile app up -d` (see README); `uv run` on the host works too.
FROM python:3.13-slim

# uv from its official image (also published as ghcr.io/astral-sh/uv); pinned like every other image here
COPY --from=astral/uv:0.11.32 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, in their own layer: code changes don't reinstall them
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --locked --no-dev

COPY app ./app

# Non-root; /data holds everything the app writes (SQLite history/checkpoints, mem0's files) and is a volume
RUN useradd --uid 10001 --home-dir /data --shell /usr/sbin/nologin citewise \
    && mkdir /data && chown citewise:citewise /data
USER citewise
VOLUME /data
ENV PATH=/app/.venv/bin:$PATH \
    DB_PATH=/data/app.db \
    MEM0_DIR=/data/mem0

EXPOSE 8000
# One worker: in-flight state (answering chats, background tasks) lives in process memory
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
