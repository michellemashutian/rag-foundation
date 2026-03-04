from __future__ import annotations
from dataclasses import dataclass
from typing import List

import numpy as np

@dataclass
class EmbeddingResult:
    vectors: List[List[float]]

def pad_or_truncate(vec: List[float], dim: int) -> List[float]:
    if len(vec) == dim:
        return vec
    if len(vec) > dim:
        return vec[:dim]
    return vec + [0.0] * (dim - len(vec))

def l2_normalize(vec: List[float]) -> List[float]:
    v = np.array(vec, dtype=np.float32)
    n = np.linalg.norm(v) + 1e-12
    v = v / n
    return v.astype(float).tolist()

class EmbeddingClient:
    def __init__(self, dim: int):
        self.dim = dim

    def embed_texts(self, texts: List[str]) -> EmbeddingResult:
        raise NotImplementedError