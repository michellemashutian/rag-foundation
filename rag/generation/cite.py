from __future__ import annotations
from typing import List, Dict
from rag.index.pgvector_store import ChunkRow

def to_context_dicts(rows: List[ChunkRow]) -> List[Dict]:
    out = []
    for r in rows:
        out.append({
            "chunk_id": r.chunk_id,
            "doc_id": r.doc_id,
            "chunk_index": r.chunk_index,
            "content": r.content,
            "source": (r.meta or {}).get("source", ""),
            "meta": r.meta or {},
            "score": r.score,
        })
    return out