
import numpy as np
import pandas as pd
import pytest

from src.retrieval.hybrid import (
    reciprocal_rank_fusion,
)


def test_rrf_formula():

    df = pd.DataFrame({
        "query_id": ["RQ1", "RQ1"],
        "openalex_id": ["W1", "W1"],
        "model": ["tfidf", "bm25"],
        "rank": [1, 3],
    })

    result = reciprocal_rank_fusion(df, k=60)

    expected = 1 / 61 + 1 / 63

    assert np.isclose(
        result.iloc[0]["score"],
        expected,
    )


def test_rrf_order():

    df = pd.DataFrame({
        "query_id": ["RQ1"] * 4,
        "openalex_id": ["W1", "W2", "W1", "W2"],
        "model": ["tfidf", "tfidf", "bm25", "bm25"],
        "rank": [1, 2, 1, 2],
    })

    result = reciprocal_rank_fusion(df)

    assert result["openalex_id"].tolist() == [
        "W1", "W2"
    ]

    assert result["rank"].tolist() == [1, 2]


def test_rrf_separate_queries():

    df = pd.DataFrame({
        "query_id": ["RQ1", "RQ2"],
        "openalex_id": ["W1", "W1"],
        "model": ["tfidf", "tfidf"],
        "rank": [1, 5],
    })

    result = reciprocal_rank_fusion(df)

    assert len(result) == 2
    assert result["rank"].tolist() == [1, 1]


def test_invalid_k():

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            pd.DataFrame(),
            k=0,
        )


def test_duplicate_rankings():

    df = pd.DataFrame({
        "query_id": ["RQ1", "RQ1"],
        "openalex_id": ["W1", "W1"],
        "model": ["tfidf", "tfidf"],
        "rank": [1, 1],
    })

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(df)
