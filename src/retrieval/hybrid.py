
from pathlib import Path

import numpy as np
import pandas as pd


RANKING_DIR = Path("research/rankings")

MODELS = [
    "tfidf",
    "bm25",
    "minilm",
    "specter2",
]

RRF_K = 60

KEY_COLUMNS = ["query_id", "openalex_id"]


def load_rankings(
    models: list[str],
) -> pd.DataFrame:

    frames = []
    reference_keys = None

    for model in models:

        path = RANKING_DIR / f"{model}_rankings.csv"

        df = pd.read_csv(path)

        if df.duplicated(KEY_COLUMNS).any():
            raise ValueError(
                f"Duplicate document-query pairs: {model}"
            )

        keys = set(
            df[KEY_COLUMNS].itertuples(
                index=False, name=None
            )
        )

        if reference_keys is None:
            reference_keys = keys

        elif keys != reference_keys:
            raise ValueError(
                f"Inconsistent document collection: {model}"
            )

        for _, group in df.groupby("query_id"):

            expected = list(
                range(1, len(group) + 1)
            )

            if sorted(group["rank"].tolist()) != expected:
                raise ValueError(
                    f"Invalid ranking: {model}"
                )

        df["model"] = model

        frames.append(df)

    return pd.concat(
        frames,
        ignore_index=True,
    )


def reciprocal_rank_fusion(
    rankings: pd.DataFrame,
    k: int = 60,
) -> pd.DataFrame:

    if k <= 0:
        raise ValueError("k must be positive")

    if rankings.duplicated(
        KEY_COLUMNS + ["model"]
    ).any():
        raise ValueError("Duplicate model rankings")

    if (rankings["rank"] < 1).any():
        raise ValueError("Ranks must be positive")

    df = rankings.copy()

    df["rrf_contribution"] = (
        1.0 / (k + df["rank"])
    )

    fused = (
        df.groupby(KEY_COLUMNS, as_index=False)
        .agg(
            score=("rrf_contribution", "sum"),
            models_count=("model", "nunique"),
        )
    )

    rank_columns = df.pivot(
        index=KEY_COLUMNS,
        columns="model",
        values="rank",
    )

    rank_columns.columns = [
        f"{name}_rank"
        for name in rank_columns.columns
    ]

    fused = fused.merge(
        rank_columns.reset_index(),
        on=KEY_COLUMNS,
        validate="one_to_one",
    )

    fused = fused.sort_values(
        ["query_id", "score", "openalex_id"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    fused["rank"] = (
        fused.groupby("query_id")
        .cumcount() + 1
    )

    fused["model"] = "rrf"

    return fused


def main():

    rankings = load_rankings(MODELS)

    print(f"Input records: {len(rankings)}")

    fused = reciprocal_rank_fusion(
        rankings,
        k=RRF_K,
    )

    metadata = (
        rankings[
            ["openalex_id", "title", "abstract"]
        ]
        .drop_duplicates("openalex_id")
    )

    fused = fused.merge(
        metadata,
        on="openalex_id",
        how="left",
        validate="many_to_one",
    )

    assert fused["models_count"].eq(
        len(MODELS)
    ).all()

    assert np.isfinite(fused["score"]).all()

    output = RANKING_DIR / "rrf_rankings.csv"

    fused.to_csv(output, index=False)

    for query_id, group in fused.groupby("query_id"):

        print(f"\n--- {query_id} ---")

        for _, row in group.head(5).iterrows():

            print(
                f"{row['rank']:2d}. "
                f"[{row['score']:.6f}] "
                f"{row['title']}"
            )

            print(
                "    Individual ranks: "
                f"TF-IDF={row['tfidf_rank']}, "
                f"BM25={row['bm25_rank']}, "
                f"MiniLM={row['minilm_rank']}, "
                f"SPECTER2={row['specter2_rank']}"
            )

    print(f"\nOutput records: {len(fused)}")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
