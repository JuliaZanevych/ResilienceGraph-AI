
import numpy as np
import pandas as pd

from src.retrieval.dense import (
    normalize_embeddings,
    similarity_matrix,
    prepare_specter_documents,
)


def test_normalize_embeddings():

    embeddings = np.array([
        [3.0, 4.0],
        [1.0, 0.0],
    ])

    normalized = normalize_embeddings(
        embeddings
    )

    norms = np.linalg.norm(
        normalized,
        axis=1,
    )

    assert np.allclose(norms, 1.0)


def test_zero_vector():

    embeddings = np.array([
        [0.0, 0.0],
    ])

    result = normalize_embeddings(
        embeddings
    )

    assert np.isfinite(result).all()
    assert np.allclose(result, 0)


def test_similarity_matrix():

    queries = np.array([
        [1.0, 0.0],
    ])

    documents = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ])

    scores = similarity_matrix(
        queries,
        documents,
    )

    assert scores.shape == (1, 3)

    assert np.allclose(
        scores,
        [[1.0, 0.0, -1.0]],
    )


def test_prepare_specter_documents():

    df = pd.DataFrame({
        "title": ["Paper A", "Paper B"],
        "abstract": ["Abstract A", None],
    })

    result = prepare_specter_documents(
        df,
        "[SEP]",
    )

    assert result == [
        "Paper A[SEP]Abstract A",
        "Paper B[SEP]",
    ]
