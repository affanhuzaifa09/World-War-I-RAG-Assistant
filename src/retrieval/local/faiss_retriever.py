from typing import Any, Dict, List, Optional

from src.retrieval.base import RetrievedDocument
from src.retrieval.retriever import load_vector_store


DEFAULT_K = 5
DEFAULT_FETCH_K = 20        # candidate pool size for MMR before re-ranking
DEFAULT_LAMBDA_MULT = 0.5   # 0 = max diversity, 1 = max relevance


def get_local_documents(
    question: str,
    vector_store: Optional[object] = None,
    k: int = DEFAULT_K,
    search_type: str = "mmr",              # "similarity" | "mmr"
    fetch_k: int = DEFAULT_FETCH_K,
    lambda_mult: float = DEFAULT_LAMBDA_MULT,
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> List[RetrievedDocument]:
    """
    Query the local FAISS vector store and adapt results into the shared
    RetrievedDocument contract.

    search_type="similarity" returns real distance scores but can return
    near-duplicate chunks from the same chapter.

    search_type="mmr" re-ranks the top fetch_k candidates to balance
    relevance against diversity, reducing redundant chunks - at the cost
    of not exposing a similarity score (LangChain's FAISS MMR does not
    return one).

    metadata_filter restricts results to matching metadata, e.g.
    {"chapter": "chapter 4"}, using FAISS's native filter support.
    """

    if vector_store is None:
        vector_store = load_vector_store()

    retrieved_documents: List[RetrievedDocument] = []

    if search_type == "similarity":

        results = vector_store.similarity_search_with_score(
            question,
            k=k,
            filter=metadata_filter,
        )

        for document, score in results:
            retrieved_documents.append(
                RetrievedDocument(
                    content=document.page_content,
                    source_type="local",
                    source_name=document.metadata.get("chapter", "Unknown Chapter"),
                    source_url=None,
                    score=float(score),
                    date=None,
                    metadata=document.metadata,
                )
            )

    elif search_type == "mmr":

        documents = vector_store.max_marginal_relevance_search(
            question,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter=metadata_filter,
        )

        for document in documents:
            retrieved_documents.append(
                RetrievedDocument(
                    content=document.page_content,
                    source_type="local",
                    source_name=document.metadata.get("chapter", "Unknown Chapter"),
                    source_url=None,
                    score=None,  # MMR trades score transparency for diversity
                    date=None,
                    metadata=document.metadata,
                )
            )

    else:
        raise ValueError(f"Unknown search_type: {search_type}")

    return retrieved_documents