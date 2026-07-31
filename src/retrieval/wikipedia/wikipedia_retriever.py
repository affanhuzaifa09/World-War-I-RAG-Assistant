from typing import List

import requests

from src.retrieval.base import RetrievedDocument
from src.retrieval.query_utils import extract_keywords

HEADERS = {
    "User-Agent": "WWIResearchAssistant/1.0 (educational project; https://github.com/affanhuzaifa09/World-War-I-RAG-Assistant)"
}

SEARCH_URL = "https://en.wikipedia.org/w/api.php"
SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
MAX_RESULTS = 3
REQUEST_TIMEOUT_SECONDS = 10


def get_wikipedia_documents(
    question: str,
    max_results: int = MAX_RESULTS,
) -> List[RetrievedDocument]:
    """
    Search Wikipedia for relevant articles and fetch each one's summary
    extract via the free public REST API - no API key required.

    Two-step: (1) title search, (2) summary fetch per title - Wikipedia's
    search endpoint returns titles only, not article text.
    """

    search_query = extract_keywords(question)

    try:
        search_response = requests.get(
            SEARCH_URL,
            params={
                "action": "query",
                "list": "search",
                "srsearch": search_query,
                "format": "json",
                "srlimit": max_results,
            },
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        search_response.raise_for_status()
    except requests.RequestException as error:
        print(f"[wikipedia_retriever] Search request failed: {error}")
        return []

    titles = [
        result["title"]
        for result in search_response.json().get("query", {}).get("search", [])
    ]


    retrieved_documents: List[RetrievedDocument] = []

    for title in titles:

        try:
            summary_response = requests.get(
                SUMMARY_URL.format(title=title.replace(" ", "_")),
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            summary_response.raise_for_status()
        except requests.RequestException:
            continue

        data = summary_response.json()
        extract = data.get("extract", "")

        if not extract:
            continue

        page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")

        retrieved_documents.append(
            RetrievedDocument(
                content=extract,
                source_type="wikipedia",
                source_name=data.get("title", title),
                source_url=page_url,
                score=None,
                date=None,
                metadata={"pageid": data.get("pageid")},
            )
        )

    return retrieved_documents


if __name__ == "__main__":

    question = "What were the main causes of World War I?"
    documents = get_wikipedia_documents(question)

    print("=" * 60)
    print(f"QUESTION: {question}")
    print("=" * 60)
    print(f"Total results: {len(documents)}\n")

    for index, document in enumerate(documents, start=1):
        print(f"Result {index}: {document.source_name}")
        print(f"URL: {document.source_url}")
        print(f"Extract: {document.content[:200]}\n")