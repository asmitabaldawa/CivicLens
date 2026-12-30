from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from analysis.bm25 import (
    BM25Retriever,
    BM25Vectorizer,
    TfidfRetriever,
    top_k_from_scores,
)

DOCUMENTS = [
    "road repair work is delayed in the north ward again",
    "clean drinking water supply reached every household",
    "the road repair schedule lists ward four for next month",
    "bus service timetable changed without public notice",
    "street lights were installed along the main market road",
]


def test_bm25_vectorizer_produces_normalised_sparse_weights():
    vectorizer = BM25Vectorizer(ngram_range=(1, 2), min_df=1, max_df=1.0)
    matrix = vectorizer.fit_transform(DOCUMENTS)

    assert sparse.issparse(matrix)
    assert matrix.shape == (len(DOCUMENTS), len(vectorizer.get_feature_names_out()))
    norms = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    assert np.allclose(norms, 1.0)
    assert np.all(vectorizer.idf_ >= 0)


def test_bm25_idf_rewards_rare_terms():
    vectorizer = BM25Vectorizer().fit(DOCUMENTS)
    names = list(vectorizer.get_feature_names_out())
    idf = dict(zip(names, vectorizer.idf_, strict=True))

    assert idf["drinking"] > idf["road"]


def test_bm25_vectorizer_requires_fit_before_transform():
    with pytest.raises(RuntimeError):
        BM25Vectorizer().transform(DOCUMENTS)


def test_bm25_vectorizer_rejects_empty_vocabulary():
    with pytest.raises(ValueError):
        BM25Vectorizer().fit(["a", "b", "c"])


def test_bm25_retriever_ranks_the_exact_document_first():
    retriever = BM25Retriever().fit(DOCUMENTS)

    ranking = retriever.top_k(DOCUMENTS[2], k=3)
    assert ranking[0][0] == 2
    assert ranking[0][1] > 0
    assert [score for _, score in ranking] == sorted([score for _, score in ranking], reverse=True)


def test_bm25_retriever_handles_unknown_and_empty_queries():
    retriever = BM25Retriever().fit(DOCUMENTS)

    assert np.allclose(retriever.get_scores("unrelated gibberish token"), 0.0)
    assert np.allclose(retriever.get_scores(""), 0.0)


def test_bm25_retriever_excludes_documents():
    retriever = BM25Retriever().fit(DOCUMENTS)
    ranking = retriever.top_k(DOCUMENTS[0], k=5, exclude={0})

    assert 0 not in [index for index, _ in ranking]


def test_bm25_retriever_batch_and_aliases():
    retriever = BM25Retriever().fit(DOCUMENTS)
    batches = retriever.top_k_batch(DOCUMENTS[:2], k=2, exclude_self=True)

    assert len(batches) == 2
    assert all(0 not in [index for index, _ in batch] for batch in batches[:1])
    assert 1 not in [index for index, _ in batches[1]]


def test_tfidf_retriever_matches_exact_document():
    retriever = TfidfRetriever().fit(DOCUMENTS)
    ranking = retriever.top_k(DOCUMENTS[4], k=2)

    assert ranking[0][0] == 4
    assert ranking[0][1] == pytest.approx(1.0)


def test_top_k_from_scores_orders_and_excludes():
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    ranking = top_k_from_scores(scores, k=3, exclude={1})

    assert [index for index, _ in ranking] == [3, 2, 0]
    assert top_k_from_scores(np.array([]), k=3) == []
    assert top_k_from_scores(np.array([np.nan, np.nan]), k=2) == []
