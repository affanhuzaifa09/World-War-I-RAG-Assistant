from datetime import datetime, timezone
from typing import List
from urllib.parse import urlparse

from ddgs import DDGS

from src.retrieval.base import RetrievedDocument


TRUSTED_DOMAINS = [
    "britannica.com",
    "archives.gov",
    "iwm.org.uk",
    "loc.gov",
    "history.state.gov",
    "nationalarchives.gov.uk",
]

MAX_RESULTS_PER_DOMAIN = 2
MAX_TOTAL_RESULTS = 6


def _is_from_trusted_domain(url: str, domain: str) -> bool:
    """
    Defense in depth: the site: operator is reliable but not a hard
    guarantee, so verify the returned URL's actual host matches the
    domain we searched for before trusting the result.

    Excludes the kids.* subdomain specifically - technically the same
    trusted domain, but not the tone appropriate for a research assistant.
    """

    host = urlparse(url).netloc.lower()

    if host.startswith("kids."):
        return False

    return host == domain or host.endswith(f".{domain}")

def get_web_documents(
    question: str,
    max_total_results: int = MAX_TOTAL_RESULTS,
) -> List[RetrievedDocument]:
    """
    Search only pre-approved trustworthy domains (never the open web),
    one domain at a time via the site: operator, and adapt results into
    the shared RetrievedDocument contract.

    Content is the search snippet, not the full scraped page - a
    deliberate trade-off for reliability and speed over depth.
    """

    retrieved_documents: List[RetrievedDocument] = []

    with DDGS() as ddgs:

        for domain in TRUSTED_DOMAINS:

            if len(retrieved_documents) >= max_total_results:
                break

            query = f"site:{domain} {question}"

            try:
                hits = ddgs.text(query, max_results=MAX_RESULTS_PER_DOMAIN)
            except Exception:
                # A single domain failing (rate limit, timeout, no results)
                # should not break retrieval from the other trusted domains.
                continue

            for hit in hits:

                url = hit.get("href", "")

                if not _is_from_trusted_domain(url, domain):
                    continue

                retrieved_documents.append(
                    RetrievedDocument(
                        content=hit.get("body", ""),
                        source_type="web",
                        source_name=hit.get("title", domain),
                        source_url=url,
                        score=None,
                        date=None,
                        metadata={
                            "domain": domain,
                            "retrieved_at": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                )

                if len(retrieved_documents) >= max_total_results:
                    break

    return retrieved_documents


if __name__ == "__main__":

    question = "What were the main causes of World War I?"

    documents = get_web_documents(question)

    print("=" * 60)
    print(f"QUESTION: {question}")
    print("=" * 60)
    print(f"Total results: {len(documents)}\n")

    for index, document in enumerate(documents, start=1):
        print(f"Result {index}")
        print("-" * 40)
        print(f"Source : {document.source_name}")
        print(f"URL    : {document.source_url}")
        print(f"Domain : {document.metadata['domain']}")
        print(f"Snippet: {document.content[:200]}")
        print()