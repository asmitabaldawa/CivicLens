"""Text cleaning and tokenisation utilities shared by every analysis module."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_RE = re.compile(r"<[^>]+>")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_TOKEN_RE = re.compile(r"[a-z][a-z0-9'\-]*|\d+(?:[.,]\d+)?%?", re.I)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")

_CONTRACTIONS = {
    "won't": "will not",
    "can't": "cannot",
    "can’t": "cannot",
    "don't": "do not",
    "don’t": "do not",
    "doesn't": "does not",
    "doesn’t": "does not",
    "didn't": "did not",
    "didn’t": "did not",
    "isn't": "is not",
    "isn’t": "is not",
    "aren't": "are not",
    "aren’t": "are not",
    "wasn't": "was not",
    "wasn’t": "was not",
    "weren't": "were not",
    "weren’t": "were not",
    "haven't": "have not",
    "haven’t": "have not",
    "hasn't": "has not",
    "hasn’t": "has not",
    "hadn't": "had not",
    "hadn’t": "had not",
    "wouldn't": "would not",
    "wouldn’t": "would not",
    "shouldn't": "should not",
    "shouldn’t": "should not",
    "couldn't": "could not",
    "couldn’t": "could not",
    "mustn't": "must not",
    "mustn’t": "must not",
    "it's": "it is",
    "it’s": "it is",
    "that's": "that is",
    "that’s": "that is",
    "there's": "there is",
    "there’s": "there is",
    "i'm": "i am",
    "i’m": "i am",
    "we're": "we are",
    "we’re": "we are",
    "they're": "they are",
    "they’re": "they are",
    "you're": "you are",
    "you’re": "you are",
    "let's": "let us",
    "let’s": "let us",
}

_EXTRA_STOPWORDS = {
    "also",
    "would",
    "could",
    "should",
    "may",
    "might",
    "must",
    "one",
    "two",
    "us",
    "im",
    "ive",
    "id",
    "dont",
    "doesnt",
    "didnt",
    "isnt",
    "arent",
    "wasnt",
    "werent",
    "cant",
    "wont",
}

STOPWORDS = frozenset(set(ENGLISH_STOP_WORDS) | _EXTRA_STOPWORDS)


def clean_text(value: object) -> str:
    """Clean a single feedback string while preserving meaning and casing."""
    if value is None:
        return ""
    try:
        if value != value:  # NaN / NaT without importing pandas
            return ""
    except Exception:
        pass
    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(r"\1", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text: object, expand_contractions: bool = True) -> str:
    """Lowercase and normalise punctuation for bag-of-words models."""
    cleaned = clean_text(text).lower()
    if expand_contractions:
        for source, target in _CONTRACTIONS.items():
            cleaned = cleaned.replace(source, target)
    cleaned = re.sub(r"[^a-z0-9%.,'\- ]+", " ", cleaned)
    cleaned = re.sub(r"(?<!\d)[.,](?!\d)", " ", cleaned)
    cleaned = re.sub(r"[\-'']+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: object, remove_stopwords: bool = False, min_length: int = 2) -> list[str]:
    """Tokenise for BM25, novelty and keyword work."""
    normalized = normalize_text(text)
    tokens = [t for t in _TOKEN_RE.findall(normalized) if len(t) >= min_length or t.isdigit()]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def is_meaningful_text(text: object, min_tokens: int = 2) -> bool:
    cleaned = clean_text(text)
    if len(cleaned) < 8:
        return False
    return len(tokenize(cleaned)) >= min_tokens


def split_sentences(text: object) -> list[str]:
    """A pragmatic sentence splitter that also breaks very long clauses."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_RE.split(cleaned) if p.strip()]
    result: list[str] = []
    for part in parts:
        if len(part) > 320:
            # Split long sentences on semicolons / coordinating conjunctions.
            sub = re.split(r";\s+|,\s+(?=(?:but|however|while|whereas|and)\b)", part, flags=re.I)
            result.extend(p.strip() for p in sub if p.strip())
        else:
            result.append(part)
    return result or [cleaned]


def split_paragraphs(text: object, min_chars: int = 40) -> list[str]:
    """Split extracted PDF/TXT/Markdown text into paragraph-like records."""
    cleaned = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    raw_parts = re.split(r"\n\s*\n", cleaned)
    parts = [re.sub(r"\s+", " ", p).strip() for p in raw_parts]
    parts = [p for p in parts if len(p) >= min_chars]
    if len(parts) >= 2:
        return parts
    # Fallback: one non-empty line per record (common for comment exports).
    lines = [re.sub(r"\s+", " ", line).strip(" -\t") for line in cleaned.splitlines()]
    lines = [line for line in lines if len(line) >= min_chars]
    return lines or ([re.sub(r"\s+", " ", cleaned).strip()] if cleaned.strip() else [])


def normalized_series(values: Iterable[object]) -> list[str]:
    return [normalize_text(value) for value in values]


def count_numbers(text: object) -> int:
    return len(_NUMBER_RE.findall(clean_text(text)))


def count_words(text: object) -> int:
    return len(tokenize(text))


def truncate(text: object, max_chars: int = 240) -> str:
    cleaned = clean_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


# --------------------------------------------------------------------------- duplicates
def drop_duplicate_records(
    frame: pd.DataFrame,
    subset: list[str] | None = None,
    keep: str = "first",
) -> tuple[pd.DataFrame, int]:
    """Remove duplicate records, returning the cleaned frame and the count dropped.

    When ``subset`` is None, full-row duplicates are removed. Otherwise only the
    listed columns are considered (useful for detecting the same comment submitted
    under different author IDs or timestamps).
    """
    before = len(frame)
    cleaned = frame.drop_duplicates(subset=subset, keep=keep)
    return cleaned, before - len(cleaned)


# --------------------------------------------------------------------------- timestamps
def normalize_timestamp(value: object) -> str | None:
    """Parse a timestamp into ISO-8601 (YYYY-MM-DD) or return None when unparseable."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = pd.to_datetime(text, errors="coerce")
    except (TypeError, ValueError):
        return None
    if parsed is None or pd.isna(parsed):
        return None
    return str(parsed.date())


# ``parse_timestamp`` is an alias kept for backwards compatibility with callers
# that expect the verb-based name.
parse_timestamp = normalize_timestamp


def normalize_timestamps(
    values: object,
    column: str | None = None,
) -> object:
    """Normalize dates to ISO-8601 (YYYY-MM-DD).

    Accepts either:

    * a list of timestamp strings -> returns a list with ``None`` for bad values;
    * a ``(frame, column)`` pair -> normalizes that column in place and returns
      ``(frame, count_fixed)``.

    Unparseable values become ``None`` (list mode) or are left unchanged
    (DataFrame mode) so downstream code can still surface them.
    """
    # List mode.
    if column is None and not isinstance(values, pd.DataFrame):
        return [normalize_timestamp(value) for value in values]

    # DataFrame mode: ``values`` is the frame, ``column`` is the column name.
    frame = values
    if column is None or column not in frame.columns:
        return frame, 0

    def _fix(value: object) -> object:
        normalized = normalize_timestamp(value)
        return normalized if normalized is not None else value

    frame = frame.copy()
    before_null = frame[column].isna().sum()
    frame[column] = frame[column].map(_fix)
    after_null = frame[column].isna().sum()
    fixed = int(max(0, before_null - after_null))
    return frame, fixed
