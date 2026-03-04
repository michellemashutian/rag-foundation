from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from rank_bm25 import BM25Okapi

from rag.index.pgvector_store import ChunkRow

def simple_tokenize(s: str) -> List[str]:
    return [t for t in s.lower().replace("\n", " ").split(" ") if t]

def rrf_fuse(vec_rows: List[ChunkRow], bm25_rows: List[ChunkRow], k: int = 60, top_k: int = 20) -> List[ChunkRow]:
    """
    Reciprocal Rank Fusion:
    score = sum(1/(k + rank))
    """
    scores: Dict[str, float] = {}
    by_id: Dict[str, ChunkRow] = {}

    def add(rows: List[ChunkRow]):
        for rank, r in enumerate(rows, start=1):
            by_id[r.chunk_id] = r
            scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (k + rank)

    add(vec_rows)
    add(bm25_rows)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    out: List[ChunkRow] = []
    for cid, sc in fused:
        r = by_id[cid]
        out.append(ChunkRow(r.chunk_id, r.doc_id, r.chunk_index, r.content, r.meta, float(sc)))
    return out

def bm25_search(all_chunks: List[ChunkRow], query: str, top_k: int = 20) -> List[ChunkRow]:
    corpus = [simple_tokenize(c.content) for c in all_chunks]
    bm25 = BM25Okapi(corpus)
    q = simple_tokenize(query)
    scores = bm25.get_scores(q)
    pairs = list(zip(all_chunks, scores))
    pairs.sort(key=lambda x: x[1], reverse=True)
    out: List[ChunkRow] = []
    for c, s in pairs[:top_k]:
        out.append(ChunkRow(c.chunk_id, c.doc_id, c.chunk_index, c.content, c.meta, float(s)))
    return out