
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

load_dotenv()

BASE_URL = "https://api.openalex.org/works"

INPUT_PATH = Path("research/paper_candidates.csv")
OUTPUT_PATH = Path("research/papers_enriched.csv")

API_KEY = os.getenv("OPENALEX_API_KEY")


def create_session() -> requests.Session:
    session = requests.Session()

    retry = Retry(
        total=4,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )

    session.mount(
        "https://",
        HTTPAdapter(max_retries=retry),
    )

    return session


def reconstruct_abstract(
    inverted_index: dict | None,
) -> str | None:

    if not inverted_index:
        return None

    tokens = [
        (position, word)
        for word, positions in inverted_index.items()
        for position in positions
    ]

    tokens.sort(key=lambda item: item[0])

    return " ".join(word for _, word in tokens)


def deduplicate_papers(df: pd.DataFrame) -> pd.DataFrame:

    directions = (
        df.groupby("openalex_id")["research_direction"]
        .agg(lambda values: "|".join(sorted(set(values))))
    )

    unique = (
        df.drop_duplicates(subset="openalex_id")
        .copy()
    )

    unique["research_direction"] = (
        unique["openalex_id"].map(directions)
    )

    return unique.reset_index(drop=True)


def fetch_metadata(
    session: requests.Session,
    paper_id: str,
) -> dict:

    work_id = paper_id.rstrip("/").split("/")[-1]

    params = {}

    if API_KEY:
        params["api_key"] = API_KEY

    response = session.get(
        f"{BASE_URL}/{work_id}",
        params=params,
        timeout=30,
    )

    response.raise_for_status()

    return response.json()


def extract_metadata(paper: dict) -> dict:

    authors = [
        item.get("author", {}).get("display_name", "")
        for item in paper.get("authorships", [])
    ]

    location = paper.get("primary_location") or {}
    source = location.get("source") or {}

    topics = [
        topic.get("display_name", "")
        for topic in paper.get("topics", [])
    ]

    abstract = reconstruct_abstract(
        paper.get("abstract_inverted_index")
    )

    return {
        "abstract": abstract,
        "authors": "; ".join(authors),
        "journal": source.get("display_name"),
        "topics": "; ".join(topics),
        "language": paper.get("language"),
        "publication_date": paper.get("publication_date"),
        "is_retracted": paper.get("is_retracted"),
        "oa_url": (
            paper.get("open_access") or {}
        ).get("oa_url"),
        "fetch_status": "success",
    }


def main():

    df = pd.read_csv(INPUT_PATH)

    print(f"Original records: {len(df)}")

    df = deduplicate_papers(df)

    print(f"Unique records: {len(df)}")

    records = []

    with create_session() as session:

        for index, row in df.iterrows():

            record = row.to_dict()

            try:
                paper = fetch_metadata(
                    session,
                    row["openalex_id"],
                )

                record.update(
                    extract_metadata(paper)
                )

            except requests.RequestException as error:

                record["abstract"] = None
                record["fetch_status"] = "failed"
                record["fetch_error"] = str(error)

            records.append(record)

            print(
                f"[{index + 1}/{len(df)}] "
                f"{row['title'][:65]} | "
                f"{record['fetch_status']}"
            )

            time.sleep(0.2)

    enriched = pd.DataFrame(records)

    enriched["has_abstract"] = (
        enriched["abstract"]
        .fillna("")
        .str.strip()
        .ne("")
    )

    enriched["abstract_word_count"] = (
        enriched["abstract"]
        .fillna("")
        .str.split()
        .str.len()
    )

    enriched.to_csv(OUTPUT_PATH, index=False)

    print("\n--- DATA QUALITY REPORT ---")
    print(f"Total papers: {len(enriched)}")
    print(f"Successful requests: "
          f"{enriched['fetch_status'].eq('success').sum()}")
    print(f"Failed requests: "
          f"{enriched['fetch_status'].eq('failed').sum()}")
    print(f"Available abstracts: "
          f"{enriched['has_abstract'].sum()}")
    print(f"Missing abstracts: "
          f"{(~enriched['has_abstract']).sum()}")
    print(f"Abstract coverage: "
          f"{enriched['has_abstract'].mean():.2%}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
