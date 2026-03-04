from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from sentence_transformers import CrossEncoder

from rag.index.pgvector_store import ChunkRow

class LocalCrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[ChunkRow], top_k: int = 6) -> List[ChunkRow]:
        pairs = [(query, c.content) for c in candidates]
        scores = self.model.predict(pairs)
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: float(x[1]), reverse=True)
        out: List[ChunkRow] = []
        for c, s in scored[:top_k]:
            out.append(ChunkRow(c.chunk_id, c.doc_id, c.chunk_index, c.content, c.meta, float(s)))
        return out