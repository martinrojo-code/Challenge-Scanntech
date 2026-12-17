# syntax=docker/dockerfile:1.7
# Imagen única para api / ingest / eval (cambia solo el comando).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src

WORKDIR /app

# 1) dependencias (capa cacheada mientras no cambie el lockfile)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --group eval

# 2) código
COPY README.md ./
COPY src ./src
COPY eval/data ./eval/data
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group eval

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data/processed /app/data/indexes /app/eval/results \
    && chown -R app:app /app/data /app/eval
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
