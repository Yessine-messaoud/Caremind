# CareMind

Agentic RAG assistant for garment care and repair. It answers only from indexed sources, cites them, and points to repair providers when needed.

> Work in progress. See [TODO.md](TODO.md).

## Quickstart

```bash
cp .env.example .env
docker compose up -d                # PostgreSQL 16 + pgvector
uv sync --extra dev
uv run python -m caremind.db.init   # create schema
uv run pytest
uv run uvicorn caremind.api.main:app --reload
```

LLM: free providers only. Ollama by default (local), Groq free tier as an option.
