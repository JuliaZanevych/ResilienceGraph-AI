
from pathlib import Path

import pandas as pd

from src.retrieval.queries import RESEARCH_QUERIES


RANKING_DIR = Path("research/rankings")
OUTPUT_DIR = Path("research/annotations")

MODELS = [
    "tfidf",
    "bm25",
    "minilm",
    "specter2",
    "rrf",
]

TOP_K = 10
RANDOM_PER_QUERY = 5
SEED = 42

KEYS = ["query_id", "openalex_id"]


def main():

    frames = []

    for model in MODELS:

        df = pd.read_csv(
            RANKING_DIR / f"{model}_rankings.csv"
        )

        top = df.loc[
            df["rank"] <= TOP_K
        ].copy()

        top["source_model"] = model

        frames.append(top)

    pooled = pd.concat(
        frames,
        ignore_index=True,
    )

    provenance = (
        pooled.groupby(KEYS)["source_model"]
        .agg(lambda x: "|".join(sorted(set(x))))
        .reset_index()
    )

    provenance["pool_type"] = "top_k"

    corpus = pd.read_csv(
        "research/papers_enriched.csv"
    )

    random_records = []

    for query_id in RESEARCH_QUERIES:

        selected_ids = set(
            provenance.loc[
                provenance["query_id"] == query_id,
                "openalex_id",
            ]
        )

        remaining = corpus.loc[
            ~corpus["openalex_id"].isin(selected_ids)
        ]

        sampled = remaining.sample(
            n=min(RANDOM_PER_QUERY, len(remaining)),
            random_state=SEED,
        )

        for paper_id in sampled["openalex_id"]:

            random_records.append({
                "query_id": query_id,
                "openalex_id": paper_id,
                "source_model": "",
                "pool_type": "random",
            })

    provenance = pd.concat(
        [
            provenance,
            pd.DataFrame(random_records),
        ],
        ignore_index=True,
    )

    annotations = provenance[KEYS].merge(
        corpus[
            [
                "openalex_id",
                "title",
                "abstract",
                "doi",
                "url",
                "has_abstract",
            ]
        ],
        on="openalex_id",
        validate="many_to_one",
    )

    annotations["query"] = (
        annotations["query_id"].map(
            RESEARCH_QUERIES
        )
    )

    annotations = annotations.sample(
        frac=1,
        random_state=SEED,
    ).reset_index(drop=True)

    annotations.insert(
        0,
        "annotation_id",
        [
            f"A{i:04d}"
            for i in range(1, len(annotations) + 1)
        ],
    )

    annotations["relevance"] = ""
    annotations["confidence"] = ""
    annotations["notes"] = ""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    annotation_path = (
        OUTPUT_DIR / "annotation_pool.csv"
    )

    annotations.to_csv(
        annotation_path,
        index=False,
    )

    provenance.to_csv(
        OUTPUT_DIR / "pool_provenance.csv",
        index=False,
    )

    print("\n--- ANNOTATION POOL REPORT ---")

    print(f"Total pairs: {len(annotations)}")

    print(
        "Unique papers:",
        annotations["openalex_id"].nunique(),
    )

    print(
        "\nPairs per query:\n",
        annotations["query_id"].value_counts()
        .sort_index(),
    )

    print(
        "\nPool types:\n",
        provenance["pool_type"].value_counts(),
    )

    print(f"\nSaved to: {annotation_path}")


if __name__ == "__main__":
    main()
