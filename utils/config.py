"""Centralized configuration for CivicLens.

All runtime settings (analysis thresholds, model names, API keys, export
defaults) live here so they can be changed in one place and read everywhere.
Values may be overridden by environment variables, which is how API credentials
and deployment-specific overrides are injected without editing source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AppConfig:
    """Application-wide configuration with environment-variable overrides."""

    # ------------------------------------------------------------------ analysis
    sentiment_backend: str = "lexicon"
    emotion_backend: str = "lexicon"
    similarity_method: str = "tfidf"
    topic_method: str = "lda"
    n_topics: int = 0
    max_rows: int = 5_000
    max_argument_comments: int = 1_500
    coordination_threshold: float = 0.80
    min_cluster_size: int = 3
    clause_min_similarity: float = 0.08
    blindspot_top_k: int = 5
    temporal_frequency: str = "auto"
    use_constructiveness_classifier: bool = True

    # ------------------------------------------------------------------ toggles
    enable_emotion: bool = True
    enable_topics: bool = True
    enable_constructiveness: bool = True
    enable_coordination: bool = True
    enable_arguments: bool = True
    enable_clause_mapping: bool = True
    enable_blindspots: bool = True
    enable_temporal: bool = True

    # ------------------------------------------------------------------ reporting
    groq_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str | None = None
    default_report_provider: str = "groq"

    # ------------------------------------------------------------------ export
    export_dir: str = "exports"
    pdf_enabled: bool = False

    # ------------------------------------------------------------------ caching
    cache_dir: str = ".cache"
    cache_models: bool = True

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Build configuration from environment variables with sensible defaults."""
        return cls(
            sentiment_backend=_env_str("CIVICLENS_SENTIMENT_BACKEND", "lexicon"),
            emotion_backend=_env_str("CIVICLENS_EMOTION_BACKEND", "lexicon"),
            similarity_method=_env_str("CIVICLENS_SIMILARITY_METHOD", "tfidf"),
            topic_method=_env_str("CIVICLENS_TOPIC_METHOD", "lda"),
            n_topics=_env_int("CIVICLENS_N_TOPICS", 0),
            max_rows=_env_int("CIVICLENS_MAX_ROWS", 5_000),
            max_argument_comments=_env_int("CIVICLENS_MAX_ARGUMENT_COMMENTS", 1_500),
            coordination_threshold=_env_float("CIVICLENS_COORDINATION_THRESHOLD", 0.80),
            min_cluster_size=_env_int("CIVICLENS_MIN_CLUSTER_SIZE", 3),
            clause_min_similarity=_env_float("CIVICLENS_CLAUSE_MIN_SIMILARITY", 0.08),
            blindspot_top_k=_env_int("CIVICLENS_BLINDSPOT_TOP_K", 5),
            temporal_frequency=_env_str("CIVICLENS_TEMPORAL_FREQUENCY", "auto"),
            use_constructiveness_classifier=_env_bool("CIVICLENS_USE_CONSTRUCTIVENESS_CLASSIFIER", True),
            enable_emotion=_env_bool("CIVICLENS_ENABLE_EMOTION", True),
            enable_topics=_env_bool("CIVICLENS_ENABLE_TOPICS", True),
            enable_constructiveness=_env_bool("CIVICLENS_ENABLE_CONSTRUCTIVENESS", True),
            enable_coordination=_env_bool("CIVICLENS_ENABLE_COORDINATION", True),
            enable_arguments=_env_bool("CIVICLENS_ENABLE_ARGUMENTS", True),
            enable_clause_mapping=_env_bool("CIVICLENS_ENABLE_CLAUSE_MAPPING", True),
            enable_blindspots=_env_bool("CIVICLENS_ENABLE_BLINDSPOTS", True),
            enable_temporal=_env_bool("CIVICLENS_ENABLE_TEMPORAL", True),
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            ollama_base_url=_env_str("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL") or None,
            default_report_provider=_env_str("CIVICLENS_DEFAULT_REPORT_PROVIDER", "groq"),
            export_dir=_env_str("CIVICLENS_EXPORT_DIR", "exports"),
            pdf_enabled=_env_bool("CIVICLENS_PDF_ENABLED", False),
            cache_dir=_env_str("CIVICLENS_CACHE_DIR", ".cache"),
            cache_models=_env_bool("CIVICLENS_CACHE_MODELS", True),
        )

    def to_pipeline_config(self) -> dict[str, Any]:
        """Export a config dict consumable by ``analysis.pipeline.run_pipeline``."""
        return {
            "sentiment_backend": self.sentiment_backend,
            "emotion_backend": self.emotion_backend,
            "similarity_method": self.similarity_method,
            "topic_method": self.topic_method,
            "n_topics": self.n_topics,
            "max_rows": self.max_rows,
            "max_argument_comments": self.max_argument_comments,
            "coordination_threshold": self.coordination_threshold,
            "min_cluster_size": self.min_cluster_size,
            "clause_min_similarity": self.clause_min_similarity,
            "blindspot_top_k": self.blindspot_top_k,
            "temporal_frequency": self.temporal_frequency,
            "use_constructiveness_classifier": self.use_constructiveness_classifier,
            "enable_emotion": self.enable_emotion,
            "enable_topics": self.enable_topics,
            "enable_constructiveness": self.enable_constructiveness,
            "enable_coordination": self.enable_coordination,
            "enable_arguments": self.enable_arguments,
            "enable_clause_mapping": self.enable_clause_mapping,
            "enable_blindspots": self.enable_blindspots,
            "enable_temporal": self.enable_temporal,
            "transformer_model": None,
        }


_CONFIG: AppConfig | None = None


def get_config() -> AppConfig:
    """Return the singleton application configuration, loading from env on first use."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = AppConfig.from_env()
    return _CONFIG


def reset_config() -> None:
    """Clear the cached configuration (mainly for tests)."""
    global _CONFIG
    _CONFIG = None


__all__ = ["AppConfig", "get_config", "reset_config"]
