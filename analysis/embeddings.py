"""Sentence-transformer semantic embeddings (optional).

Used as a semantic similarity signal for clause matching and coordination-risk
detection. The model is loaded once per process and cached so expensive model
loading is not repeated. When sentence-transformers is not installed, every
function raises a clear :class:`EmbeddingUnavailable` error so callers can fall
back to TF-IDF.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

_MODEL = None
_MODEL_NAME: str | None = None


class EmbeddingUnavailable(RuntimeError):
    """Raised when sentence-transformers is not installed or a model fails to load."""


def is_available() -> bool:
    """Return True only when sentence-transformers can be imported."""
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def _load_model(model_name: str = "all-MiniLM-L6-v2"):
    """Load (and process-cache) a sentence-transformers model."""
    global _MODEL, _MODEL_NAME
    if not is_available():
        raise EmbeddingUnavailable(
            "sentence-transformers is not installed. Install requirements-optional.txt "
            "or choose the TF-IDF/BM25 method."
        )
    from sentence_transformers import SentenceTransformer  # type: ignore

    if _MODEL is None or _MODEL_NAME != model_name:
        _MODEL = SentenceTransformer(model_name)
        _MODEL_NAME = model_name
    return _MODEL


def encode(
    texts: Sequence[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
    normalize_embeddings: bool = True,
) -> np.ndarray:
    """Encode texts into semantic vectors.

    Returns a 2-D float array of shape ``(len(texts), embedding_dim)``.
    """
    documents = [str(text or "") for text in texts]
    model = _load_model(model_name)
    embeddings = model.encode(
        documents,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(embeddings, dtype=float)


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Row-normalised cosine similarity between embedded texts."""
    embeddings = np.asarray(embeddings, dtype=float)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normalized = embeddings / norms
    return np.clip(normalized @ normalized.T, -1.0, 1.0)
