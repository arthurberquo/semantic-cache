"""Local sentence embeddings, normalized to length 1."""

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(MODEL, cache_dir=str(CACHE_DIR / "models"))


def embed(texts: Sequence[str]) -> np.ndarray:
    vectors = np.array(list(_model().embed(list(texts))), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
