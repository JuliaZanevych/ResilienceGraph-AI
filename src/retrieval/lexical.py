
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS,
)
from sklearn.metrics.pairwise import cosine_similarity

from src.retrieval.queries import RESEARCH_QUERIES


INPUT_PATH = Path("research/papers_enriched.csv")
OUTPUT_DIR = Path("research/rankings")


def tokenize(text: str) -> list[str]:
    tokens = re.findall(
        r"\b[a-zA-Z][a-zA-Z0-9]*\b",
        text.lower(),
    )

    return [
        token
        for token in tokens
        if token not in ENGLISH_STOP_WORDS
    ]


def prepare_documents(df: pd.DataFrame) -> list[str]:

    titles = df["title"].fillna("").str.strip()
    abstracts = df["abstract"].fillna("").str.strip()

    documents = (
        titles + " " + abstracts
    ).str.strip()

    return documents.tolist()


def tfidf_retrieval(
    documents: list[str],
    queries: list[str],
) -> np.ndarray:

    vectorizer = TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        norm="l2",
    )

    document_matrix = vectorizer.fit_transform(
        documents
    )

    query_matrix = vectorizer.transform(queries)

    scores = cosine_similarity(
        query_matrix,
        document_matrix,
    )

    print(
        "TF-IDF vocabulary size:",
        len(vectorizer.vocabulary_),
    )

    return scores


def bm25_retrieval(
    documents: list[str],
    queries: list[str],
) -> np.ndarray:

    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    bm25 = BM25Okapi(
        tokenized_documents,
        k1=1.5,
        b=0.75,
    )

    scores = [
        bm25.get_scores(tokenize(query))
        for query in queries
    ]

    return np.asarray(scores)


def create_ranking(
    df: pd.DataFrame,
    scores: np.ndarray,
    query_ids: list[str],
    model_name: str,
) -> pd.DataFrame:

    rankings = []

    for query_index, query_id in enumerate(query_ids):

        ranked = df.copy()

        ranked["query_id"] = query_id
        ranked["model"] = model_name
        ranked["score"] = scores[query_index]

        ranked = ranked.sort_values(
            ["score", "openalex_id"],
            ascending=[False, True],
        ).reset_index(drop=True)

        ranked["rank"] = np.arange(
            1, len(ranked) + 1
        )

        rankings.append(ranked)

    return pd.concat(
        rankings,
        ignore_index=True,
    )


def print_top_results(
    rankings: pd.DataFrame,
    top_k: int = 5,
) -> None:

    for query_id in rankings["query_id"].unique():

        print(f"\n--- {query_id} ---")

        subset = rankings.loc[
            rankings["query_id"] == query_id
        ].head(top_k)

        for _, row in subset.iterrows():

            print(
                f"{row['rank']:2d}. "
                f"[{row['score']:.4f}] "
                f"{row['title']}"
            )


def main():

    df = pd.read_csv(INPUT_PATH)

    assert df["openalex_id"].is_unique

    documents = prepare_documents(df)

    query_ids = list(RESEARCH_QUERIES.keys())
    queries = list(RESEARCH_QUERIES.values())

    print(f"Documents: {len(documents)}")
    print(f"Queries: {len(queries)}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    methods = {
        "tfidf": tfidf_retrieval,
        "bm25": bm25_retrieval,
    }

    for model_name, retrieval_function in methods.items():

        scores = retrieval_function(
            documents,
            queries,
        )

        assert scores.shape == (
            len(queries),
            len(documents),
        )

        assert np.isfinite(scores).all()

        rankings = create_ranking(
            df,
            scores,
            query_ids,
            model_name,
        )

        output_path = (
            OUTPUT_DIR / f"{model_name}_rankings.csv"
        )

        rankings.to_csv(
            output_path,
            index=False,
        )

        print(f"\n=== {model_name.upper()} ===")
        print_top_results(rankings)

        print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
