
import pandas as pd

from src.preprocessing.prepare_literature import (
    reconstruct_abstract,
    deduplicate_papers,
)


def test_reconstruct_abstract():

    index = {
        "learning": [2],
        "Graph": [0],
        "deep": [1],
    }

    assert reconstruct_abstract(index) == (
        "Graph deep learning"
    )


def test_reconstruct_repeated_words():

    index = {
        "data": [0, 2],
        "and": [1],
    }

    assert reconstruct_abstract(index) == (
        "data and data"
    )


def test_missing_abstract():

    assert reconstruct_abstract(None) is None
    assert reconstruct_abstract({}) is None


def test_deduplicate_papers():

    df = pd.DataFrame({
        "openalex_id": ["W1", "W1", "W2"],
        "research_direction": ["D1", "D3", "D2"],
        "title": ["Paper A", "Paper A", "Paper B"],
    })

    result = deduplicate_papers(df)

    assert len(result) == 2

    paper_a = result.loc[
        result["openalex_id"] == "W1"
    ].iloc[0]

    assert paper_a["research_direction"] == "D1|D3"
