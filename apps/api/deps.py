from __future__ import annotations

import os

from rag.index.pgvector_store import PgVectorStore
from rag.embeddings.local_st import LocalSTEmbedding
from rag.embeddings.openai_embed import OpenAIEmbedding
from rag.retrieval.rerank import LocalCrossEncoderReranker
from rag.generation.llm import NoneLLM, OpenAIChatLLM, OllamaLLM

def get_store() -> PgVectorStore:
    db = os.environ["DATABASE_URL"]
    dim = int(os.getenv("VECTOR_DIM", "1536"))
    store = PgVectorStore(db, dim=dim)
    store.init_db()
    return store

def get_embedder():
    provider = os.getenv("EMBEDDING_PROVIDER", "local").lower()
    dim = int(os.getenv("VECTOR_DIM", "1536"))
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for EMBEDDING_PROVIDER=openai")
        model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        return OpenAIEmbedding(api_key=api_key, model=model, dim=dim)
    model = os.getenv("LOCAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    return LocalSTEmbedding(model_name=model, dim=dim)

def get_reranker():
    if os.getenv("ENABLE_RERANK", "true").lower() != "true":
        return None
    provider = os.getenv("RERANK_PROVIDER", "local").lower()
    if provider in ("none", "off"):
        return None
    model = os.getenv("LOCAL_RERANK_MODEL", "BAAI/bge-reranker-base")
    return LocalCrossEncoderReranker(model_name=model)

def get_llm():
    provider = os.getenv("LLM_PROVIDER", "none").lower()
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
        model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
        return OpenAIChatLLM(api_key=api_key, model=model)
    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        return OllamaLLM(base_url=base_url, model=model)
    return NoneLLM()