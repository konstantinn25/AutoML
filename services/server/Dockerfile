# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS base
FROM base AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app

# Для проверки общего uv.lock нужны манифесты всех участников workspace.
COPY pyproject.toml uv.lock ./
COPY packages/automl-core/pyproject.toml packages/automl-core/
COPY packages/automl-db/pyproject.toml packages/automl-db/
COPY services/server/pyproject.toml services/server/
COPY services/worker/pyproject.toml services/worker/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --package server --no-dev --no-editable --no-install-workspace

COPY packages/automl-core/src/ packages/automl-core/src/
COPY packages/automl-db/src/ packages/automl-db/src/
COPY services/worker/src/ services/worker/src/
COPY services/server/src/ services/server/src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --package server --no-dev --no-editable

FROM base AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 10001 automl \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin automl \
    && install -d -o automl -g automl /data
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    AUTOML_STORAGE_ROOT=/data
COPY --from=build /app/.venv /app/.venv
COPY alembic.ini ./
COPY packages/automl-db/migrations/ packages/automl-db/migrations/
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
