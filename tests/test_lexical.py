
import numpy as np
import pandas as pd

from src.retrieval.lexical import (
    tokenize,
    prepare_documents,
    tfidf_retrieval,
    bm25_retrieval,
    create_ranking,
)


def test_tokenize():

    result = tokenize(
        "The Graph Neural Network!"
    )

    assert result == [
        "graph", "neural", "network"
    ]


def test_prepare_documents():

    df = pd.DataFrame({
        "title": ["Graph learning", "Recovery"],
        "abstract": ["Neural networks", None],
    })

    assert prepare_documents(df) == [
        "Graph learning Neural networks",
        "Recovery",
    ]


def test_tfidf_relevance():

    documents = [
        "graph neural networks",
        "cooking recipes",
        "marine biology",
    ]

    scores = tfidf_retrieval(
        documents,
        ["graph neural networks"],
    )

    assert scores.shape == (1, 3)
    assert np.argmax(scores[0]) == 0


def test_bm25_relevance():

    documents = [
        "graph neural networks",
        "cooking recipes",
        "marine biology",
        "financial statistics",
        "medical diagnosis",
    ]

    scores = bm25_retrieval(
        documents,
        ["graph neural networks"],
    )

    assert scores.shape == (1, 5)
    assert np.argmax(scores[0]) == 0


def test_create_ranking():

    df = pd.DataFrame({
        "openalex_id": ["W1", "W2", "W3"],
        "title": ["A", "B", "C"],
    })

    scores = np.array([
        [0.1, 0.9, 0.5]
    ])

    result = create_ranking(
        df,
        scores,
        ["RQ1"],
        "tfidf",
    )

    assert result["openalex_id"].tolist() == [
        "W2", "W3", "W1"
    ]

    assert result["rank"].tolist() == [1, 2, 3]
