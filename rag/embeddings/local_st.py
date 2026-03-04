from __future__ import annotations

from typing import List

from sentence_transformers import SentenceTransformer

from .base import EmbeddingClient, EmbeddingResult, l2_normalize, pad_or_truncate

class LocalSTEmbedding(EmbeddingClient):
    def __init__(self, model_name: str, dim: int):
        super().__init__(dim=dim)
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        embs = self.model.encode(texts, normalize_embeddings=False, show_progress_bar=False)
        out: List[List[float]] = []
        for e in embs:
            vec = e.astype(float).tolist()
            vec = pad_or_truncate(vec, self.dim)
            vec = l2_normalize(vec)
            out.append(vec)
        return EmbeddingResult(vectors=out)