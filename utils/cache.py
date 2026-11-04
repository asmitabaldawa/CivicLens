"""Disk-backed caching for expensive models and repeated computations.

Uses :mod:`joblib` (already a project dependency) to persist trained
vectorizers, topic models and similarity matrices between runs. Caching is
opt-in via :data:`CIVICLENS_CACHE_MODELS` (default ``true``) and the cache
root defaults to ``.cache/``.

Example::

    from utils.cache import model_cache
    vectorizer = model_cache.get("tfidf_vectorizer")
    if vectorizer is None:
        vectorizer = TfidfVectorizer().fit(texts)
        model_cache.set("tfidf_vectorizer", vectorizer)
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

import joblib

_CACHE_DIR = os.getenv("CIVICLENS_CACHE_DIR", ".cache")
_ENABLED = os.getenv("CIVICLENS_CACHE_MODELS", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _cache_path(key: str) -> str:
    safe = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    return os.path.join(_CACHE_DIR, f"{safe}.joblib")


class ModelCache:
    """Small key/value cache backed by joblib on disk."""

    def __init__(self, enabled: bool = _ENABLED, cache_dir: str = _CACHE_DIR) -> None:
        self.enabled = enabled
        self.cache_dir = cache_dir
        if self.enabled:
            os.makedirs(self.cache_dir, exist_ok=True)

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        path = _cache_path(key)
        if not os.path.exists(path):
            return None
        try:
            return joblib.load(path)
        except Exception:
            # A corrupt cache file should never break a run.
            try:
                os.remove(path)
            except OSError:
                pass
            return None

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        os.makedirs(self.cache_dir, exist_ok=True)
        path = _cache_path(key)
        try:
            joblib.dump(value, path)
        except Exception:
            # Caching is a performance optimisation; failures are non-fatal.
            pass

    def clear(self) -> None:
        if not self.enabled or not os.path.isdir(self.cache_dir):
            return
        for name in os.listdir(self.cache_dir):
            if name.endswith(".joblib"):
                try:
                    os.remove(os.path.join(self.cache_dir, name))
                except OSError:
                    pass


# Singleton cache used across the application.
model_cache = ModelCache()


__all__ = ["ModelCache", "model_cache"]
