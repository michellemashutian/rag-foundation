from __future__ import annotations

import os
import time
from fastapi import APIRouter
from pydantic import BaseModel, Field

from rag.retrieval.hybrid import bm25_search, rrf_fuse
from rag.retrieval.postprocess import dedup_by_content, trim_for_budget
from rag.generation.cite import to_context_dicts
from rag.generation.prompts import build_user_prompt

router = APIRouter()

class ChatRequest(BaseModel):
    question: str
    top_k: int = 6
    recall_k: int = 50
    debug: bool = True

class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]
    debug: dict | None = None

@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    from apps.api.deps import get_store, get_embedder, get_reranker, get_llm

    t0 = time.time()
    store = get_store()
    embedder = get_embedder()
    reranker = get_reranker()
    llm = get_llm()

    # 1) vector recall
    qvec = embedder.embed_texts([req.question]).vectors[0]
    vec_rows = store.vector_search(qvec, top_k=req.recall_k)

    # 2) optional bm25 recall
    enable_bm25 = os.getenv("ENABLE_BM25", "true").lower() == "true"
    bm25_rows = []
    if enable_bm25:
        # demo-style: BM25 over all chunks (fine for small/medium corpora)
        all_chunks = store.get_all_chunks(limit=8000)
        bm25_rows = bm25_search(all_chunks, req.question, top_k=req.recall_k)

    # 3) fuse
    fused = rrf_fuse(vec_rows, bm25_rows, top_k=max(req.recall_k, 30)) if enable_bm25 else vec_rows

    # 4) postprocess
    fused = dedup_by_content(fused)
    # 5) rerank
    if reranker is not None:
        reranked = reranker.rerank(req.question, fused[:max(req.recall_k, 30)], top_k=req.top_k)
    else:
        reranked = fused[:req.top_k]

    reranked = trim_for_budget(reranked, max_total_chars=12000)
    contexts = to_context_dicts(reranked)

    user_prompt = build_user_prompt(req.question, contexts)
    answer = await llm.generate(user_prompt)

    debug = None
    if req.debug:
        debug = {
            "enable_bm25": enable_bm25,
            "recall_k": req.recall_k,
            "top_k": req.top_k,
            "vec_top_ids": [r.chunk_id for r in vec_rows[:10]],
            "bm25_top_ids": [r.chunk_id for r in bm25_rows[:10]] if enable_bm25 else [],
            "final_ids": [r.chunk_id for r in reranked],
            "latency_ms": int((time.time() - t0) * 1000),
        }

    return ChatResponse(answer=answer, citations=contexts, debug=debug)