from typing import List, Optional

import requests

from src.retrieval.base import RetrievedDocument
from src.retrieval.query_utils import extract_keywords


GUTENDEX_API_URL = "https://gutendex.com/books"
MAX_RESULTS = 5
REQUEST_TIMEOUT_SECONDS = 20


def _query_gutendex(topic: str, max_results: int) -> List[dict]:
    """
    Single Gutendex request. Returns raw result dicts, or [] on failure
    (network error or genuinely zero matches - caller decides what to
    do with an empty result).
    """

    try:
        response = requests.get(
            GUTENDEX_API_URL,
            params={"topic": topic},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"[book_retriever] Gutendex request failed: {error}")
        return []

    return response.json().get("results", [])[:max_results]


def get_book_documents(
    question: str,
    max_results: int = MAX_RESULTS,
) -> List[RetrievedDocument]:
    """
    Search Project Gutenberg's public-domain catalog via the unofficial
    Gutendex API and adapt matches into the shared RetrievedDocument
    contract.

    Uses the topic parameter (subjects/bookshelves), not search
    (titles/authors only). Gutendex's topic matching appears to require
    most/all query words to appear in a subject heading - a fully
    extracted keyword set (e.g. "causes World War I") can over-constrain
    the match even when the core topic is covered. If the full query
    returns nothing, retries with a shorter, broader fallback -
    progressive query relaxation, a standard technique for external
    search APIs with strict or unpredictable matching behavior.

    Scope note: this returns book-level matches, not passage-level
    excerpts - Gutendex indexes catalog metadata, not full book text.
    """

    search_query = extract_keywords(question)

    results = _query_gutendex(search_query, max_results)

    if not results:
        capitalized_words = [word for word in search_query.split() if word[0].isupper()]
        fallback_query = " ".join(capitalized_words)

        if fallback_query and fallback_query != search_query:
            results = _query_gutendex(fallback_query, max_results)

    retrieved_documents: List[RetrievedDocument] = []

    for book in results:

        title = book.get("title", "Unknown Title")
        authors = ", ".join(
            author.get("name", "Unknown Author") for author in book.get("authors", [])
        ) or "Unknown Author"
        subjects = ", ".join(book.get("subjects", [])[:5])

        content = f"{title} by {authors}."
        if subjects:
            content += f" Subjects: {subjects}."

        text_url = book.get("formats", {}).get("text/plain; charset=utf-8")

        retrieved_documents.append(
            RetrievedDocument(
                content=content,
                source_type="primary_source",   # was "book"
                source_name=title,
                source_url=text_url,
                score=None,
                date=None,
                metadata={
                    "author": authors,
                    "subjects": book.get("subjects", []),
                    "gutenberg_id": book.get("id"),
                },
            )
        )

    return retrieved_documents


if __name__ == "__main__":

    question = "What were the main causes of World War I?"

    documents = get_book_documents(question)

    print("=" * 60)
    print(f"QUESTION: {question}")
    print("=" * 60)
    print(f"Total results: {len(documents)}\n")

    for index, document in enumerate(documents, start=1):
        print(f"Result {index}")
        print("-" * 40)
        print(f"Title  : {document.source_name}")
        print(f"Author : {document.metadata['author']}")
        print(f"URL    : {document.source_url}")
        print(f"Content: {document.content}")
        print()