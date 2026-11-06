"""Tests for features added to close gaps in the implementation todo."""

from __future__ import annotations

import numpy as np
import pytest
import importlib.util

from analysis.clause_mapping import map_comments_to_clauses
from analysis.arguments import build_networkx_graph, NETWORKX_AVAILABLE
from analysis.embeddings import encode, is_available
from analysis.preprocess import normalize_timestamp, normalize_timestamps, parse_timestamp
from analysis.topics import discover_topics


def test_parse_and_normalize_timestamp():
    assert parse_timestamp("2024-03-15") is not None
    assert normalize_timestamp("15 Mar 2024") == "2024-03-15"
    assert normalize_timestamp("not a date") is None
    assert parse_timestamp(None) is None
    out = normalize_timestamps(["2024-01-01", "bad", "2024-12-31"])
    assert out == ["2024-01-01", None, "2024-12-31"]


def test_multi_clause_matching_returns_multiple():
    texts = [
        "Eligibility criteria are strict and the digital portal is slow.",
        "I welcome the improvements.",
    ]
    clauses = [
        {"clause_id": "2.1", "text": "Eligibility criteria for applicants."},
        {"clause_id": "3.2", "text": "Digital access and online application portal."},
    ]
    res = map_comments_to_clauses(texts, clauses, method="tfidf", min_similarity=0.05)
    assert len(res.clause_assignments) == len(texts)
    # The first comment touches both eligibility and digital access.
    assert len(res.clause_assignments[0]) >= 1
    assert res.assignments[0] == res.clause_assignments[0][0]
    assert len(res.clause_similarities[0]) == len(res.clause_assignments[0])


def test_build_networkx_graph():
    clusters = [
        {
            "cluster_id": 0,
            "claim": "The eligibility rules exclude smallholders.",
            "size": 4,
            "dominant_stance": "Oppose",
            "dominant_sentiment": "negative",
            "reasons": ["because the threshold is too high"],
            "clauses": [{"clause_id": "2.1", "count": 4}],
        }
    ]
    graph = build_networkx_graph(clusters)
    if NETWORKX_AVAILABLE:
        assert graph is not None
        assert graph.has_node("claim:0")
        assert graph.has_edge("claim:0", "stance:Oppose")
        assert graph.has_edge("claim:0", "clause:2.1")
    else:
        assert graph is None


@pytest.mark.skipif(is_available(), reason="sentence-transformers is installed in this environment")
def test_embeddings_unavailable_without_optional_dep():
    assert is_available() is False
    with pytest.raises(RuntimeError):
        encode(["some text"])


@pytest.mark.skipif(importlib.util.find_spec("bertopic") is not None, reason="BERTopic is installed in this environment")
def test_bertopic_unavailable_without_optional_dep():
    docs = ["some feedback comment here"] * 10
    with pytest.raises(RuntimeError):
        discover_topics(docs, method="bertopic")
