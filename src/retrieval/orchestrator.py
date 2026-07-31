from typing import Dict, List, Optional

from src.retrieval.base import RetrievedDocument


def _local(question: str, vector_store=None, **kwargs) -> List[RetrievedDocument]:

    from src.retrieval.local.faiss_retriever import get_local_documents

    if vector_store is None:
        raise ValueError("local source requires a vector_store")

    return get_local_documents(
        question,
        vector_store=vector_store,
        k=kwargs.get("k", 5),
        search_type=kwargs.get("search_type", "mmr"),
        metadata_filter=kwargs.get("metadata_filter"),
    )


def _web(question: str, vector_store=None, **kwargs) -> List[RetrievedDocument]:

    from src.retrieval.web.web_retriever import get_web_documents

    return get_web_documents(question)


def _book(question: str, vector_store=None, **kwargs) -> List[RetrievedDocument]:

    from src.retrieval.books.book_retriever import get_book_documents

    return get_book_documents(question)


def _newspaper(question: str, vector_store=None, **kwargs) -> List[RetrievedDocument]:

    from src.retrieval.newspapers.newspaper_retriever import get_newspaper_documents

    return get_newspaper_documents(question)


SOURCE_RETRIEVERS = {
    "local": _local,
    "web": _web,
    "book": _book,
    "newspaper": _newspaper,
}


def get_documents(
    source: str,
    question: str,
    vector_store=None,
    **kwargs,
) -> List[RetrievedDocument]:
    """
    Single entry point for any individual source. Every retriever
    returns the same RetrievedDocument contract, so callers never need
    to know which source they asked for.
    """

    if source not in SOURCE_RETRIEVERS:
        raise ValueError(
            f"Unknown source: {source}. Choose from {list(SOURCE_RETRIEVERS.keys())}"
        )

    return SOURCE_RETRIEVERS[source](question, vector_store=vector_store, **kwargs)


def get_hybrid_documents(
    question: str,
    vector_store=None,
    sources: Optional[List[str]] = None,
    max_per_source: int = 3,
    max_total: int = 10,
    **kwargs,
) -> List[RetrievedDocument]:
    """
    Query multiple sources and merge results via round-robin
    interleaving by source, not by score.

    Scores aren't comparable across sources - local FAISS only exposes
    real scores in similarity mode (None in MMR), and web/book/newspaper
    retrievers never expose one at all. Sorting by score would silently
    favor whichever source happens to have one. Round-robin guarantees
    every selected source is represented, trading strict relevance
    ranking for balanced coverage - the same idea as MMR's diversity
    trade-off in Module 3, applied at the source level instead of chunk level.
    """

    if sources is None:
        sources = list(SOURCE_RETRIEVERS.keys())

    per_source_results: Dict[str, List[RetrievedDocument]] = {}

    for source in sources:

        try:
            documents = get_documents(source, question, vector_store=vector_store, **kwargs)
        except Exception as error:
            print(f"[orchestrator] {source} retriever failed: {error}")
            documents = []

        per_source_results[source] = documents[:max_per_source]

    merged: List[RetrievedDocument] = []

    max_results_in_any_source = max(
        (len(documents) for documents in per_source_results.values()),
        default=0,
    )

    for index in range(max_results_in_any_source):

        for source in sources:

            documents = per_source_results[source]

            if index < len(documents):
                merged.append(documents[index])

                if len(merged) >= max_total:
                    return merged

    return merged


if __name__ == "__main__":

    from src.retrieval.retriever import load_vector_store

    vector_store = load_vector_store()
    question = "What were the main causes of World War I?"

    print("=" * 60)
    print("HYBRID MODE - all four sources")
    print("=" * 60)

    hybrid_documents = get_hybrid_documents(question, vector_store=vector_store)

    print(f"Total merged results: {len(hybrid_documents)}\n")

    for index, document in enumerate(hybrid_documents, start=1):
        print(f"{index}. [{document.source_type}] {document.source_name}")

    print("\n" + "=" * 60)
    print("HYBRID MODE - web + book only (local and newspaper excluded)")
    print("=" * 60)

    partial_documents = get_hybrid_documents(
        question,
        vector_store=vector_store,
        sources=["web", "book"],
    )

    print(f"Total merged results: {len(partial_documents)}\n")

    for index, document in enumerate(partial_documents, start=1):
        print(f"{index}. [{document.source_type}] {document.source_name}")


def _wikipedia(question: str, vector_store=None, **kwargs) -> List[RetrievedDocument]:
    from src.retrieval.wikipedia.wikipedia_retriever import get_wikipedia_documents
    return get_wikipedia_documents(question)


SOURCE_RETRIEVERS = {
    "local": _local,
    "web": _web,
    "book": _book,
    "newspaper": _newspaper,
    "wikipedia": _wikipedia,
}