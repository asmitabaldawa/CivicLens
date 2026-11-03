"""Sentiment analysis backends.

Backends
--------
lexicon      Fast, offline, transparent rule-based baseline (default).
tfidf        TF-IDF + Logistic Regression trained on supplied labels.
bm25         Best Match 25 features + Logistic Regression (the comparator).
transformer  Optional RoBERTa/DistilBERT pipeline (requires requirements-optional).

The lexicon backend is deliberately conservative: it is a baseline, not a
validated production classifier. The Model Comparison page exists to measure
the difference rather than hide it.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .bm25 import BM25Vectorizer
from .lexicon import (
    CONTRAST_WORDS,
    DIMINISHERS,
    EMOJI_SENTIMENT,
    INTENSIFIERS,
    NEGATIVE_WORDS,
    NEGATION_WORDS,
    POSITIVE_WORDS,
    STRONG_NEGATIVE_WORDS,
    WEAK_POSITIVE_WORDS,
)
from .preprocess import clean_text, tokenize

SENTIMENT_LABELS = ("negative", "neutral", "positive")
_DEFAULT_TRANSFORMER = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Module-level cache for expensive transformer pipelines so a model is loaded
# once per process and reused across analysers and reruns.
_TRANSFORMER_PIPELINE_CACHE: dict[tuple[str, str], object] = {}


def _get_cached_pipeline(task: str, model_name: str):
    """Load and cache a Hugging Face pipeline keyed by (task, model)."""
    import importlib.util

    if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
        raise RuntimeError("transformers and torch are required for cached pipeline loading.")
    from transformers import pipeline  # type: ignore

    key = (task, model_name)
    if key not in _TRANSFORMER_PIPELINE_CACHE:
        _TRANSFORMER_PIPELINE_CACHE[key] = pipeline(
            task,
            model=model_name,
            tokenizer=model_name,
            truncation=True,
            max_length=512,
            device=-1,
        )
    return _TRANSFORMER_PIPELINE_CACHE[key]

# Multi-word cues that a bag-of-words lexicon misses ("too low", "not clear").
_NEGATIVE_PHRASES: tuple[tuple[str, float], ...] = (
    ("too low", 1.4),
    ("too late", 1.2),
    ("too rigid", 1.2),
    ("too short", 1.1),
    ("too expensive", 1.5),
    ("not clear", 1.3),
    ("unclear", 1.2),
    ("not usable", 1.4),
    ("not listed", 1.1),
    ("not updated", 1.2),
    ("not aware", 1.2),
    ("have not heard", 1.2),
    ("has not been updated", 1.3),
    ("not accepted", 1.2),
    ("no written reason", 1.3),
    ("without a", 0.6),
    ("instead of", 0.8),
    ("more than four months", 1.4),
    ("took months", 1.2),
    ("takes months", 1.2),
    ("delay", 0.9),
    ("delays", 0.9),
    ("delayed", 0.9),
    ("pending", 0.8),
    ("crash", 1.2),
    ("crashed", 1.2),
    ("excludes", 1.2),
    ("excluded", 1.2),
    ("exclusion", 1.0),
    ("lose the entire", 1.3),
    ("cliff edge", 1.2),
    ("at high interest", 1.1),
    ("poor proxy", 1.1),
    ("does not cover", 1.3),
    ("does not fit", 1.2),
    ("will worsen", 1.3),
    ("face difficulty", 1.2),
    ("not happy", 1.2),
    ("not satisfied", 1.2),
    ("no time", 1.1),
    ("vote-bank", 1.1),
)

_POSITIVE_PHRASES: tuple[tuple[str, float], ...] = (
    ("right model", 1.2),
    ("right approach", 1.2),
    ("right priority", 1.1),
    ("welcome step", 1.2),
    ("welcome but", 0.4),
    ("good start", 0.9),
    ("well designed", 1.2),
    ("well-designed", 1.2),
    ("good idea", 0.8),
    ("reduces middlemen", 1.2),
    ("reduces leakage", 1.2),
    ("build trust", 1.1),
    ("good initiative", 1.2),
    ("deserves adequate funding", 1.0),
    ("is necessary", 0.8),
    ("reasonable start", 0.8),
    ("positive step", 1.1),
    ("important step", 1.0),
    ("support the scheme", 1.2),
    ("i support", 1.1),
    ("thank you", 1.1),
    ("keep it up", 1.0),
)

_QUESTION_STARTS = (
    "will ",
    "what ",
    "when ",
    "how ",
    "is ",
    "are ",
    "can ",
    "could ",
    "should ",
    "does ",
    "do ",
    "who ",
    "why ",
    "where ",
)


@dataclass
class SentimentResult:
    labels: list[str]
    polarity: np.ndarray
    confidence: np.ndarray
    probabilities: dict[str, np.ndarray]
    backend: str
    warnings: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.labels)


class BaseSentimentAnalyzer:
    name = "base"
    display_name = "Base"

    def predict(self, texts: Sequence[str]) -> SentimentResult:  # pragma: no cover - interface
        raise NotImplementedError


def _probabilities_from_score(score: float) -> dict[str, float]:
    magnitude = abs(score)
    neutral = max(0.06, 1.0 - min(0.88, magnitude / 3.2))
    remainder = 1.0 - neutral
    if score >= 0:
        positive_share = 0.55 + 0.45 * min(1.0, magnitude / 3.0)
        positive = remainder * positive_share
        negative = remainder * (1.0 - positive_share)
    else:
        negative_share = 0.55 + 0.45 * min(1.0, magnitude / 3.0)
        negative = remainder * negative_share
        positive = remainder * (1.0 - negative_share)
    return {"positive": positive, "neutral": neutral, "negative": negative}


class LexiconSentimentAnalyzer(BaseSentimentAnalyzer):
    name = "lexicon"
    display_name = "Lexicon baseline"

    def predict_one(self, text: str) -> tuple[str, float, float, dict[str, float]]:
        cleaned = clean_text(text)
        tokens = tokenize(cleaned, remove_stopwords=False)
        if not tokens:
            return "neutral", 0.0, 0.35, {"positive": 0.15, "neutral": 0.7, "negative": 0.15}

        lower_tokens = [token.lower() for token in tokens]
        contrast_index = next(
            (idx for idx, token in enumerate(lower_tokens) if token in CONTRAST_WORDS),
            None,
        )

        pos_score = 0.0
        neg_score = 0.0
        for idx, token in enumerate(lower_tokens):
            base = 0.0
            if token in STRONG_NEGATIVE_WORDS:
                base = -1.6
            elif token in NEGATIVE_WORDS:
                base = -1.0
            elif token in WEAK_POSITIVE_WORDS:
                base = 0.55
            elif token in POSITIVE_WORDS:
                base = 1.0
            if base == 0.0:
                continue

            window = lower_tokens[max(0, idx - 3) : idx]
            if any(word in NEGATION_WORDS for word in window):
                base *= -0.85
            if any(word in INTENSIFIERS for word in window):
                base *= 1.45
            if any(word in DIMINISHERS for word in window):
                base *= 0.6

            if contrast_index is not None:
                base *= 1.25 if idx > contrast_index else 0.6

            if base > 0:
                pos_score += base
            else:
                neg_score += -base

        lowered_clean = cleaned.lower()
        for phrase, weight in _NEGATIVE_PHRASES:
            if phrase in lowered_clean:
                neg_score += weight
        for phrase, weight in _POSITIVE_PHRASES:
            if phrase in lowered_clean:
                pos_score += weight

        # Questions that simply ask for clarification are usually neutral even
        # when they contain words like "rejected" or "exclusion".
        is_question = "?" in text or lowered_clean.startswith(_QUESTION_STARTS)
        if is_question and abs(pos_score - neg_score) < 2.2:
            pos_score *= 0.55
            neg_score *= 0.55

        emoji_score = sum(EMOJI_SENTIMENT.get(char, 0.0) for char in cleaned)
        score = (pos_score - neg_score) + emoji_score
        polarity = float(np.tanh(score / 2.6))
        probabilities = _probabilities_from_score(score)

        if score >= 0.75:
            label = "positive"
        elif score <= -0.75:
            label = "negative"
        else:
            label = "neutral"

        hits = pos_score + neg_score
        confidence = float(
            np.clip(
                0.35 + abs(polarity) * 0.55 + min(hits, 4.0) * 0.04,
                0.35,
                0.97,
            )
        )
        if label == "neutral":
            confidence = float(np.clip(0.5 + (0.75 - abs(score)) * 0.2, 0.5, 0.78))
        return label, polarity, confidence, probabilities

    def predict(self, texts: Sequence[str]) -> SentimentResult:
        labels: list[str] = []
        polarity: list[float] = []
        confidence: list[float] = []
        probabilities = {"positive": [], "neutral": [], "negative": []}
        for text in texts:
            label, score, conf, probs = self.predict_one(text)
            labels.append(label)
            polarity.append(score)
            confidence.append(conf)
            for key in probabilities:
                probabilities[key].append(probs[key])
        return SentimentResult(
            labels=labels,
            polarity=np.asarray(polarity, dtype=float),
            confidence=np.asarray(confidence, dtype=float),
            probabilities={key: np.asarray(values, dtype=float) for key, values in probabilities.items()},
            backend=self.name,
        )


class SklearnSentimentAnalyzer(BaseSentimentAnalyzer):
    """TF-IDF or BM25 features with a balanced Logistic Regression head."""

    def __init__(self, method: str = "tfidf", max_features: int | None = 12_000, C: float = 2.0) -> None:
        if method not in {"tfidf", "bm25"}:
            raise ValueError("method must be 'tfidf' or 'bm25'")
        self.method = method
        self.name = method
        self.display_name = "TF-IDF + Logistic Regression" if method == "tfidf" else "BM25 + Logistic Regression"
        self.max_features = max_features
        self.C = C
        self.pipeline: Pipeline | None = None
        self.classes_: np.ndarray | None = None

    def _build_pipeline(self) -> Pipeline:
        if self.method == "bm25":
            vectorizer = BM25Vectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.98,
                max_features=self.max_features,
            )
        else:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.98,
                max_features=self.max_features,
                sublinear_tf=True,
                strip_accents="unicode",
            )
        classifier = LogisticRegression(
            C=self.C,
            class_weight="balanced",
            max_iter=3_000,
            solver="lbfgs",
            random_state=42,
        )
        return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "SklearnSentimentAnalyzer":
        frame = pd.DataFrame({"text": list(texts), "label": list(labels)})
        frame = frame[frame["label"].isin(SENTIMENT_LABELS)]
        frame = frame[frame["text"].astype(str).str.strip().str.len() > 0]
        if frame["label"].nunique() < 2:
            raise ValueError("At least two sentiment classes are needed to train a classifier.")
        if len(frame) < 6:
            raise ValueError("At least 6 labelled examples are needed to train a classifier.")
        counts = frame["label"].value_counts()
        if counts.min() < 2:
            raise ValueError("Each sentiment class needs at least 2 labelled examples.")
        self.pipeline = self._build_pipeline()
        self.pipeline.fit(frame["text"].tolist(), frame["label"].tolist())
        self.classes_ = np.asarray(self.pipeline.named_steps["classifier"].classes_)
        return self

    def predict(self, texts: Sequence[str]) -> SentimentResult:
        if self.pipeline is None or self.classes_ is None:
            raise RuntimeError("SklearnSentimentAnalyzer must be fitted before prediction.")
        texts = [str(text or "") for text in texts]
        if not texts:
            return SentimentResult([], np.array([]), np.array([]), {}, self.name)
        predicted = self.pipeline.predict(texts)
        probability_matrix = self.pipeline.predict_proba(texts)
        class_to_index = {label: idx for idx, label in enumerate(self.classes_)}
        probabilities = {
            label: probability_matrix[:, class_to_index[label]] if label in class_to_index else np.zeros(len(texts))
            for label in SENTIMENT_LABELS
        }
        polarity = probabilities["positive"] - probabilities["negative"]
        confidence = probability_matrix.max(axis=1)
        return SentimentResult(
            labels=[str(label) for label in predicted],
            polarity=np.asarray(polarity, dtype=float),
            confidence=np.asarray(confidence, dtype=float),
            probabilities=probabilities,
            backend=self.name,
        )

    def top_features(self, n: int = 8) -> dict[str, list[str]]:
        """Return the strongest vocabulary terms per class (transparency aid)."""
        if self.pipeline is None:
            return {}
        vectorizer = self.pipeline.named_steps["vectorizer"]
        classifier = self.pipeline.named_steps["classifier"]
        feature_names = np.asarray(vectorizer.get_feature_names_out())
        output: dict[str, list[str]] = {}
        for class_index, class_label in enumerate(self.classes_):
            coefficients = classifier.coef_[class_index] if classifier.coef_.shape[0] > 1 else classifier.coef_[0]
            order = np.argsort(coefficients)[::-1][:n]
            output[str(class_label)] = [str(feature_names[idx]) for idx in order]
        return output


class TransformerSentimentAnalyzer(BaseSentimentAnalyzer):
    name = "transformer"
    display_name = "Transformer"

    def __init__(self, model_name: str | None = None, batch_size: int = 16) -> None:
        self.model_name = model_name or _DEFAULT_TRANSFORMER
        self.batch_size = batch_size
        self._pipeline = None
        self.warnings: list[str] = []

    @staticmethod
    def is_available() -> bool:
        return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            self._pipeline = _get_cached_pipeline("text-classification", self.model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load transformer model '{self.model_name}'. "
                "Check your internet connection or install requirements-optional.txt. "
                f"Details: {exc}"
            ) from exc
        return self._pipeline

    def _map_label(self, raw_label: str) -> str:
        label = str(raw_label).lower()
        if label in {"label_0", "negative", "neg", "0"}:
            return "negative"
        if label in {"label_1", "neutral", "neu"}:
            return "neutral"
        if label in {"label_2", "positive", "pos", "1"}:
            return "positive"
        if "pos" in label:
            return "positive"
        if "neg" in label:
            return "negative"
        return "neutral"

    def predict(self, texts: Sequence[str]) -> SentimentResult:
        classifier = self._load()
        outputs = classifier(list(texts), batch_size=self.batch_size)
        labels: list[str] = []
        confidence: list[float] = []
        probabilities = {"positive": [], "neutral": [], "negative": []}
        for item in outputs:
            if isinstance(item, dict):
                item = [item]
            scores = {self._map_label(entry["label"]): float(entry["score"]) for entry in item}
            total = sum(scores.values()) or 1.0
            scores = {key: value / total for key, value in scores.items()}
            for key in probabilities:
                probabilities[key].append(scores.get(key, 0.0))
            label = max(scores, key=scores.get)
            labels.append(label)
            confidence.append(float(scores[label]))
        polarity = np.asarray(probabilities["positive"]) - np.asarray(probabilities["negative"])
        return SentimentResult(
            labels=labels,
            polarity=polarity,
            confidence=np.asarray(confidence, dtype=float),
            probabilities={key: np.asarray(values, dtype=float) for key, values in probabilities.items()},
            backend=self.name,
            warnings=self.warnings,
        )


def build_sentiment_analyzer(
    backend: str = "lexicon",
    texts: Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    transformer_model: str | None = None,
) -> tuple[BaseSentimentAnalyzer, list[str]]:
    """Build a sentiment backend, returning ``(analyzer, warnings)``."""
    backend = (backend or "lexicon").lower()
    warnings: list[str] = []
    if backend == "auto":
        backend = "lexicon"

    if backend == "lexicon":
        return LexiconSentimentAnalyzer(), warnings
    if backend in {"tfidf", "bm25"}:
        if texts is None or labels is None:
            raise ValueError("Training a sentiment classifier requires labelled examples.")
        analyzer = SklearnSentimentAnalyzer(method=backend)
        analyzer.fit(texts, labels)
        return analyzer, warnings
    if backend == "transformer":
        if not TransformerSentimentAnalyzer.is_available():
            raise RuntimeError(
                "Transformer backend is not installed. Install requirements-optional.txt "
                "or choose the lexicon/TF-IDF/BM25 backend."
            )
        analyzer = TransformerSentimentAnalyzer(model_name=transformer_model)
        return analyzer, warnings
    raise ValueError(f"Unknown sentiment backend: {backend}")


def summarize_sentiment(labels: Sequence[str], polarity: Sequence[float] | None = None) -> dict:
    labels = [str(label) for label in labels]
    total = len(labels)
    counts = {label: labels.count(label) for label in SENTIMENT_LABELS}
    percentages = {label: (count / total * 100 if total else 0.0) for label, count in counts.items()}
    mean_polarity = float(np.mean(polarity)) if polarity is not None and len(polarity) else 0.0
    dominant = max(counts, key=counts.get) if total else "neutral"
    return {
        "total": total,
        "counts": counts,
        "percentages": percentages,
        "mean_polarity": mean_polarity,
        "dominant": dominant,
    }


def add_sentiment_columns(
    df: pd.DataFrame,
    text_col: str,
    result: SentimentResult,
) -> pd.DataFrame:
    frame = df.copy()
    frame["sentiment_label"] = result.labels
    frame["sentiment_score"] = np.round(result.polarity, 4)
    frame["sentiment_confidence"] = np.round(result.confidence, 4)
    for label in SENTIMENT_LABELS:
        frame[f"sentiment_prob_{label}"] = np.round(result.probabilities.get(label, np.zeros(len(frame))), 4)
    return frame


def sentiment_statistics_by(frame: pd.DataFrame, group_col: str) -> pd.DataFrame:
    grouped = (
        frame.groupby(group_col, dropna=False)["sentiment_label"]
        .value_counts(normalize=True)
        .unstack(fill_value=0.0)
        .reindex(columns=list(SENTIMENT_LABELS), fill_value=0.0)
        * 100
    )
    counts = frame.groupby(group_col, dropna=False).size().rename("comments")
    result = grouped.round(1).join(counts)
    return result.reset_index()
