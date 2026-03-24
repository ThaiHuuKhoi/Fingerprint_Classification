from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class RetrievalResult:
    path: str
    score: float


class CosineSimilarityRetriever:
    """Single-responsibility retriever using cosine similarity."""

    def retrieve_top_k(
        self,
        query_vector: np.ndarray,
        db_features: np.ndarray,
        db_paths: Sequence[str],
        top_k: int = 5,
    ) -> List[RetrievalResult]:
        sims = cosine_similarity(query_vector.reshape(1, -1), db_features).ravel()
        top_idx = np.argsort(-sims)[:top_k]
        return [RetrievalResult(path=str(db_paths[i]), score=float(sims[i])) for i in top_idx]
