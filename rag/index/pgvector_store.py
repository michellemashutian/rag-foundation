from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Tuple

import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

DEFAULT_DIM = int(os.getenv("VECTOR_DIM", "1536"))

@dataclass
class ChunkRow:
    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    meta: dict
    score: float

class PgVectorStore:
    def __init__(self, database_url: str, dim: int = DEFAULT_DIM):
        self.dim = dim
        self.engine: Engine = create_engine(database_url, pool_pre_ping=True)

    def init_db(self) -> None:
        schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
        with open(schema_path, "r", encoding="utf-8") as f:
            schema_sql = f.read()
        # sanity check for dim
        if f"VECTOR({self.dim})" not in schema_sql:
            raise RuntimeError(
                f"schema.sql VECTOR dim does not match VECTOR_DIM={self.dim}. "
                f"Please update rag/index/schema.sql to VECTOR({self.dim})."
            )
        with self.engine.begin() as conn:
            for stmt in [s.strip() for s in schema_sql.split(";") if s.strip()]:
                conn.execute(text(stmt))

    def upsert_document(self, source: str, meta: dict) -> str:
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        with self.engine.begin() as conn:
            conn.execute(
                text("INSERT INTO documents (id, source, meta) VALUES (:id, :source, :meta)"),
                {"id": doc_id, "source": source, "meta": json.dumps(meta)},
            )
        return doc_id

    def delete_document(self, doc_id: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(text("DELETE FROM documents WHERE id=:id"), {"id": doc_id})

    def upsert_chunks(
        self,
        doc_id: str,
        chunks: Iterable[Tuple[int, str, dict, List[float]]],
    ) -> int:
        """
        chunks: (chunk_index, content, meta, embedding_list)
        """
        inserted = 0
        with self.engine.begin() as conn:
            for chunk_index, content, meta, emb in chunks:
                if len(emb) != self.dim:
                    raise ValueError(f"Embedding dim {len(emb)} != store dim {self.dim}")
                chunk_id = f"chk_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    text(
                        """
                        INSERT INTO chunks (id, doc_id, chunk_index, content, meta, embedding)
                        VALUES (:id, :doc_id, :chunk_index, :content, :meta, :embedding)
                        """
                    ),
                    {
                        "id": chunk_id,
                        "doc_id": doc_id,
                        "chunk_index": int(chunk_index),
                        "content": content,
                        "meta": json.dumps(meta),
                        "embedding": emb,
                    },
                )
                inserted += 1
        return inserted

    def vector_search(self, query_embedding: List[float], top_k: int = 20) -> List[ChunkRow]:
        if len(query_embedding) != self.dim:
            raise ValueError(f"Query embedding dim {len(query_embedding)} != store dim {self.dim}")
        # cosine distance: smaller is closer
        sql = text(
            """
            SELECT id, doc_id, chunk_index, content, meta,
                   (1 - (embedding <=> :qvec)) AS score
            FROM chunks
            ORDER BY embedding <=> :qvec
            LIMIT :k
            """
        )
        with self.engine.begin() as conn:
            rows = conn.execute(sql, {"qvec": query_embedding, "k": int(top_k)}).fetchall()

        out: List[ChunkRow] = []
        for r in rows:
            out.append(
                ChunkRow(
                    chunk_id=r[0],
                    doc_id=r[1],
                    chunk_index=r[2],
                    content=r[3],
                    meta=r[4] if isinstance(r[4], dict) else json.loads(r[4]),
                    score=float(r[5]),
                )
            )
        return out

    def get_all_chunks(self, limit: int = 5000) -> List[ChunkRow]:
        sql = text(
            """
            SELECT id, doc_id, chunk_index, content, meta, 0.0 as score
            FROM chunks
            ORDER BY doc_id, chunk_index
            LIMIT :k
            """
        )
        with self.engine.begin() as conn:
            rows = conn.execute(sql, {"k": int(limit)}).fetchall()
        out: List[ChunkRow] = []
        for r in rows:
            out.append(
                ChunkRow(
                    chunk_id=r[0],
                    doc_id=r[1],
                    chunk_index=r[2],
                    content=r[3],
                    meta=r[4] if isinstance(r[4], dict) else json.loads(r[4]),
                    score=float(r[5]),
                )
            )
        return out