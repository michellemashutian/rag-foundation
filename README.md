# rag-foundation

Production-ready RAG skeleton:
- Ingestion: PDF/DOCX/TXT
- Chunking: recursive splitter + overlap
- Index: Postgres + pgvector
- Retrieval: vector + optional BM25 + RRF fusion
- Rerank: local CrossEncoder (optional)
- Generation: OpenAI / Ollama / none
- Citations: chunk_id-based grounding

## Quickstart

```bash
cp .env.example .env
docker compose up --build
```

Open: http://localhost:8000/docs

## Ingest

POST /ingest (upload pdf/docx/txt)

## Chat

POST /chat
```
{"question":"...", "top_k":6, "recall_k":50, "debug":true}
```

## Two tracks
### Local OSS track (default)

- EMBEDDING_PROVIDER=local
- RERANK_PROVIDER=local
- LLM_PROVIDER=ollama or none

### API track

- EMBEDDING_PROVIDER=openai
- LLM_PROVIDER=openai
- set OPENAI_API_KEY

