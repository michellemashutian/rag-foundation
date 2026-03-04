from __future__ import annotations

from typing import List

from openai import OpenAI

from .base import EmbeddingClient, EmbeddingResult, l2_normalize, pad_or_truncate

class OpenAIEmbedding(EmbeddingClient):
    def __init__(self, api_key: str, model: str, dim: int):
        super().__init__(dim=dim)
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        out: List[List[float]] = []
        for item in resp.data:
            vec = list(item.embedding)
            vec = pad_or_truncate(vec, self.dim)
            vec = l2_normalize(vec)
            out.append(vec)
        return EmbeddingResult(vectors=out)