from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.coordination import (
    add_coordination_columns,
    analyze_coordination,
    cluster_similarity_frame,
)

NEAR_DUPLICATES = [
    "The new farm payment portal is fast and the application process is simple.",
    "The new farm payment portal is fast and the application process is easy.",
    "The new farm payment portal is fast and the application process is clear.",
    "The new farm payment portal is quick and the application process is simple.",
    "The new farm payment portal is quick and the application process is easy.",
    "The new farm payment portal is quick and the application process is clear.",
]
DISTINCT = [
    "The bus route was changed without notice and students are waiting longer.",
    "Our ward needs a new drainage line before the monsoon season begins.",
    "The health centre has no paediatrician on weekends.",
    "Street lights near the market have been broken for three weeks.",
    "The ration shop opens late and the queue is very long.",
    "Waste collection has improved since the new contractor arrived.",
]


def test_near_duplicates_form_a_review_cluster():
    dates = pd.date_range("2026-03-01 09:00", periods=6, freq="7min")
    authors = ["USR-1", "USR-2", "USR-3", "USR-1", "USR-2", "USR-3"]

    result = analyze_coordination(
        NEAR_DUPLICATES,
        dates=dates,
        authors=authors,
        sentiment_labels=["positive"] * 6,
        threshold=0.45,
        min_cluster_size=3,
    )

    assert result.summary["n_clusters"] == 1
    assert result.summary["flagged_comments"] == 6
    assert result.is_flagged.all()
    cluster = result.clusters[0]
    assert cluster["size"] == 6
    assert cluster["author_count"] == 6
    assert cluster["unique_authors"] == 3
    assert cluster["time_span_hours"] < 1
    assert cluster["risk_band"] in {"Moderate similarity concentration", "Elevated similarity concentration"}
    assert cluster["shared_terms"]
    assert result.warnings[-1].startswith("Similarity clusters surface patterns")


def test_distinct_comments_produce_no_cluster():
    result = analyze_coordination(DISTINCT, threshold=0.95, min_cluster_size=3)

    assert result.summary["n_clusters"] == 0
    assert result.summary["flagged_comments"] == 0
    assert not result.is_flagged.any()
    assert result.cluster_ids.tolist() == [-1] * len(DISTINCT)


def test_coordination_without_dates_or_authors_records_warnings():
    result = analyze_coordination(NEAR_DUPLICATES[:4], threshold=0.75, min_cluster_size=2)

    joined = " ".join(result.warnings)
    assert "No date/time column" in joined
    assert "No author/respondent column" in joined


def test_coordination_survives_text_without_usable_terms():
    result = analyze_coordination(["a", "b", "c"], threshold=0.5, min_cluster_size=2)

    assert result.summary["n_clusters"] == 0
    assert not result.is_flagged.any()
    assert any("No usable lexical terms" in warning for warning in result.warnings)


def test_coordination_accepts_bm25_representation():
    result = analyze_coordination(NEAR_DUPLICATES, threshold=0.3, min_cluster_size=3, method="bm25")

    assert result.method == "bm25"
    assert result.summary["method"] == "BM25"
    assert result.summary["n_clusters"] >= 1


def test_add_coordination_columns_preserves_frame():
    frame = pd.DataFrame({"comment": ["a", "b", "c"]})
    result = analyze_coordination(["a", "b", "c"], threshold=0.5, min_cluster_size=2)

    enriched = add_coordination_columns(frame, result)
    assert list(frame.columns) == ["comment"]
    assert enriched["coordination_cluster"].tolist() == result.cluster_ids.tolist()
    assert enriched["coordination_flag"].tolist() == result.is_flagged.tolist()
    assert len(enriched["coordination_similarity"]) == 3


def test_cluster_similarity_frame_self_similarity_and_fallback():
    frame = cluster_similarity_frame(NEAR_DUPLICATES[:3], [0, 1, 2])
    assert frame.shape == (3, 3)
    assert np.allclose(np.diag(frame.to_numpy()), 1.0)

    fallback = cluster_similarity_frame(["a", "b", "c"], [0, 1, 2])
    assert np.allclose(fallback.to_numpy(), np.eye(3))
