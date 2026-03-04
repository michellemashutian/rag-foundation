from __future__ import annotations
from typing import List, Set

from rag.index.pgvector_store import ChunkRow

def dedup_by_content(rows: List[ChunkRow], max_chars: int = 2200) -> List[ChunkRow]:
    seen: Set[str] = set()
    out: List[ChunkRow] = []
    for r in rows:
        key = (r.content[:max_chars]).strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out

def trim_for_budget(rows: List[ChunkRow], max_total_chars: int = 12000) -> List[ChunkRow]:
    out: List[ChunkRow] = []
    total = 0
    for r in rows:
        if total + len(r.content) > max_total_chars:
            break
        out.append(r)
        total += len(r.content)
    return out