
import gc
import time
from pathlib import Path
from xml.parsers.expat import model

import numpy as np
import pandas as pd
import torch

from adapters import AutoAdapterModel
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer

from src.retrieval.queries import RESEARCH_QUERIES
from src.retrieval.lexical import (
    prepare_documents,
    create_ranking,
    print_top_results,
)


INPUT_PATH = Path("research/papers_enriched.csv")
OUTPUT_DIR = Path("research/rankings")
EMBEDDING_DIR = Path("data/processed/embeddings")

MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPECTER_MODEL = "allenai/specter2_base"

BATCH_SIZE = 8


def get_device() -> str:

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def normalize_embeddings(
    embeddings: np.ndarray,
) -> np.ndarray:

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True,
    )

    return embeddings / np.maximum(norms, 1e-12)


def similarity_matrix(
    query_embeddings: np.ndarray,
    document_embeddings: np.ndarray,
) -> np.ndarray:

    queries = normalize_embeddings(
        query_embeddings
    )

    documents = normalize_embeddings(
        document_embeddings
    )

    return queries @ documents.T


def minilm_embeddings(
    documents: list[str],
    queries: list[str],
    device: str,
) -> tuple[np.ndarray, np.ndarray]:

    model = SentenceTransformer(
        MINILM_MODEL,
        device=device,
    )

    print(
        "MiniLM maximum sequence length:",
        model.max_seq_length,
    )

    document_embeddings = model.encode(
        documents,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    query_embeddings = model.encode(
        queries,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return document_embeddings, query_embeddings


def prepare_specter_documents(
    df: pd.DataFrame,
    sep_token: str,
) -> list[str]:

    titles = df["title"].fillna("").str.strip()
    abstracts = df["abstract"].fillna("").str.strip()

    return (
        titles + sep_token + abstracts
    ).tolist()


@torch.inference_mode()
def encode_specter(
    texts: list[str],
    model,
    tokenizer,
    device: str,
) -> np.ndarray:

    embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        outputs = model(**inputs)

        # SPECTER2 uses the first token embedding.
        cls_embeddings = (
            outputs.last_hidden_state[:, 0, :]
        )

        embeddings.append(
            cls_embeddings.cpu().numpy()
        )

        print(
            f"Encoded: "
            f"{min(start + BATCH_SIZE, len(texts))}"
            f"/{len(texts)}"
        )

    return normalize_embeddings(
        np.concatenate(embeddings, axis=0)
    )


def specter_embeddings(
    df: pd.DataFrame,
    queries: list[str],
    device: str,
) -> tuple[np.ndarray, np.ndarray]:

    tokenizer = AutoTokenizer.from_pretrained(
        SPECTER_MODEL
    )

    model = AutoAdapterModel.from_pretrained(
        SPECTER_MODEL
    )

    model.load_adapter(
        "allenai/specter2",
        source="hf",
        load_as="document",
    )

    model.load_adapter(
        "allenai/specter2_adhoc_query",
        source="hf",
        load_as="query",
    )

    model.to(device)
    model.eval()

    documents = prepare_specter_documents(
        df,
        tokenizer.sep_token,
    )

    model.set_active_adapters("document")

    print("Active document adapter:", model.active_adapters)
    assert model.active_adapters is not None

    document_embeddings = encode_specter(
        documents,
        model,
        tokenizer,
        device,
    )

    model.set_active_adapters("query")

    print("Active query adapter:", model.active_adapters)
    assert model.active_adapters is not None

    query_embeddings = encode_specter(
        queries,
        model,
        tokenizer,
        device,
    )

    return document_embeddings, query_embeddings


def save_results(
    df: pd.DataFrame,
    model_name: str,
    document_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    query_ids: list[str],
) -> None:

    scores = similarity_matrix(
        query_embeddings,
        document_embeddings,
    )

    assert scores.shape == (
        len(query_ids),
        len(df),
    )

    assert np.isfinite(scores).all()

    rankings = create_ranking(
        df,
        scores,
        query_ids,
        model_name,
    )

    rankings.to_csv(
        OUTPUT_DIR / f"{model_name}_rankings.csv",
        index=False,
    )

    np.savez_compressed(
        EMBEDDING_DIR / f"{model_name}.npz",
        documents=document_embeddings,
        queries=query_embeddings,
        document_ids=df["openalex_id"].to_numpy(
            dtype=str
        ),
        query_ids=np.asarray(query_ids, dtype=str),
    )

    print(
        "Document embeddings:",
        document_embeddings.shape,
    )

    print(
        "Query embeddings:",
        query_embeddings.shape,
    )

    print_top_results(rankings)


def main():

    df = pd.read_csv(INPUT_PATH)

    assert df["openalex_id"].is_unique

    documents = prepare_documents(df)
    queries = list(RESEARCH_QUERIES.values())
    query_ids = list(RESEARCH_QUERIES.keys())

    device = get_device()

    print(f"Device: {device}")
    print(f"Documents: {len(documents)}")
    print(f"Queries: {len(queries)}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    EMBEDDING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    methods = {
        "minilm": lambda: minilm_embeddings(
            documents, queries, device
        ),
        "specter2": lambda: specter_embeddings(
            df, queries, device
        ),
    }

    for name, encode in methods.items():

        print(f"\n=== {name.upper()} ===")

        start = time.perf_counter()

        doc_emb, query_emb = encode()

        save_results(
            df,
            name,
            doc_emb,
            query_emb,
            query_ids,
        )

        elapsed = time.perf_counter() - start

        print(f"Runtime: {elapsed:.2f} seconds")

        gc.collect()

        if device == "mps":
            torch.mps.empty_cache()

        elif device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
