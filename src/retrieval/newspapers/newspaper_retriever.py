from typing import List

import requests

from src.retrieval.base import RetrievedDocument
from src.retrieval.query_utils import extract_keywords


CHRONICLING_AMERICA_URL = "https://www.loc.gov/collections/chronicling-america/"
DEFAULT_START_DATE = "1914-01-01"
DEFAULT_END_DATE = "1918-12-31"
MAX_RESULTS = 5
REQUEST_TIMEOUT_SECONDS = 20


def get_newspaper_documents(
    question: str,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    max_results: int = MAX_RESULTS,
) -> List[RetrievedDocument]:
    """
    Search Chronicling America (Library of Congress historic newspapers)
    via the loc.gov JSON API and adapt results into the shared
    RetrievedDocument contract.

    Note: Chronicling America's own dedicated API was retired in 2025 -
    this uses the current loc.gov collections API, not the legacy
    chroniclingamerica.loc.gov endpoint that most documentation online
    still references.

    Defaults to the World War I era (1914-1918) - a deliberate scope
    choice for this project, not an API limitation.

    Scope note: content is a metadata-based description (newspaper,
    date, snippet), not full OCR article text - similar to the books
    retriever, full-text extraction would require a second request per
    specific page, out of scope for this version.
    """

    search_query = extract_keywords(question)

    params = {
        "qs": search_query,
        "dl": "page",
        "start_date": start_date,
        "end_date": end_date,
        "searchType": "advanced",
        "ops": "AND",
        "fo": "json",
        "c": max_results,
    }

    try:
        response = requests.get(
            CHRONICLING_AMERICA_URL,
            params=params,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"[newspaper_retriever] Chronicling America request failed: {error}")
        return []

    results = response.json().get("results", [])

    retrieved_documents: List[RetrievedDocument] = []

    for item in results[:max_results]:

        title = item.get("title", "Untitled Newspaper Page")
        date = item.get("date")
        url = item.get("id") or item.get("url")

        description_field = item.get("description")
        if isinstance(description_field, list):
            snippet = " ".join(description_field[:2])
        elif isinstance(description_field, str):
            snippet = description_field
        else:
            snippet = ""

        content_parts = [title]
        if date:
            content_parts.append(f"({date})")
        if snippet:
            content_parts.append(f"- {snippet}")

        content = " ".join(content_parts)

        retrieved_documents.append(
            RetrievedDocument(
                content=content,
                source_type="newspaper",
                source_name=title,
                source_url=url,
                score=None,
                date=date,
                metadata={
                    "partof": item.get("partof", []),
                    "original_format": item.get("original_format", []),
                },
            )
        )

    return retrieved_documents


if __name__ == "__main__":

    question = "war declared"

    documents = get_newspaper_documents(question)

    print("=" * 60)
    print(f"QUESTION: {question}")
    print(f"DATE RANGE: {DEFAULT_START_DATE} to {DEFAULT_END_DATE}")
    print("=" * 60)
    print(f"Total results: {len(documents)}\n")

    for index, document in enumerate(documents, start=1):
        print(f"Result {index}")
        print("-" * 40)
        print(f"Title  : {document.source_name}")
        print(f"Date   : {document.date}")
        print(f"URL    : {document.source_url}")
        print(f"Content: {document.content}")
        print()