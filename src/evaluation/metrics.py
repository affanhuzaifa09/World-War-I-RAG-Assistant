from dataclasses import dataclass
from typing import List, Optional

from src.retrieval.base import RetrievedDocument


@dataclass
class QueryMetrics:
    """
    Retrieval + generation performance and quality metrics for a single
    query. Exists to make retrieval quality measurable and comparable,
    not just anecdotal - this is the evidence layer for interview
    discussions about retrieval quality.
    """

    embedding_model: str
    search_type: str
    k_used: int
    num_chunks_retrieved: int
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    average_similarity_score: Optional[float] = None
    chat_history_turns: int = 0


def compute_average_score(documents: List[RetrievedDocument]) -> Optional[float]:
    """
    Averages retrieval scores across documents. Returns None when scores
    aren't available (e.g. MMR mode, which trades score transparency for
    diversity - see faiss_retriever.py) rather than a misleading 0.0.
    """

    scores = [document.score for document in documents if document.score is not None]

    if not scores:
        return None

    return sum(scores) / len(scores)


def format_metrics(metrics: QueryMetrics) -> str:
    """
    Human-readable metrics summary, shared by both the CLI test block
    and the Streamlit UI so the two never drift out of sync.
    """

    lines = [
        f"Embedding Model     : {metrics.embedding_model}",
        f"Search Type         : {metrics.search_type}",
        f"k (chunks requested): {metrics.k_used}",
        f"Chunks Retrieved    : {metrics.num_chunks_retrieved}",
        f"Retrieval Time      : {metrics.retrieval_time_ms:.1f} ms",
        f"Generation Time     : {metrics.generation_time_ms:.1f} ms",
        f"Total Response Time : {metrics.total_time_ms:.1f} ms",
    ]

    if metrics.average_similarity_score is not None:
        lines.append(f"Avg Similarity Score: {metrics.average_similarity_score:.4f}")
    else:
        lines.append("Avg Similarity Score: N/A (mmr mode)")

    if metrics.chat_history_turns:
        lines.append(f"Chat History Turns  : {metrics.chat_history_turns}")

    return "\n".join(lines)