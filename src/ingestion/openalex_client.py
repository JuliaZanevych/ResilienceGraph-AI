
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.openalex.org/works"

QUERIES = {
    "D1": "post disaster recovery prediction",
    "D2": "post disaster essential services accessibility",
    "D3": "spatiotemporal graph neural networks disaster recovery",
    "D4": "multimodal disaster assessment",
    "D5": "missing data uncertainty graph neural networks",
    "D6": "Ukraine infrastructure recovery assessment",
}


def search_papers(query: str, limit: int = 25) -> list[dict]:
    params = {
        "search": query,
        "filter": "from_publication_date:2015-01-01",
        "per_page": limit,
    }

    api_key = os.getenv("OPENALEX_API_KEY")

    if api_key:
        params["api_key"] = api_key

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=60,
    )

    response.raise_for_status()

    return response.json().get("results", [])


def parse_paper(paper: dict, direction: str) -> dict:
    location = paper.get("primary_location") or {}

    return {
        "openalex_id": paper.get("id"),
        "title": paper.get("title"),
        "year": paper.get("publication_year"),
        "doi": paper.get("doi"),
        "url": location.get("landing_page_url"),
        "research_direction": direction,
        "publication_type": paper.get("type"),
        "cited_by_count": paper.get("cited_by_count"),
        "is_open_access": paper.get(
            "open_access", {}
        ).get("is_oa"),
        "review_status": "Pending",
    }


def main():
    records = []

    for direction, query in QUERIES.items():
        print(f"Searching {direction}: {query}")

        papers = search_papers(query)

        records.extend(
            parse_paper(paper, direction)
            for paper in papers
        )

        time.sleep(1)

    df = pd.DataFrame(records)

    df = df.drop_duplicates(
        subset=["openalex_id", "research_direction"]
    )

    output = Path("research/paper_candidates.csv")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(output, index=False)

    print(f"Records collected: {len(df)}")
    print(f"Unique papers: {df['openalex_id'].nunique()}")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
