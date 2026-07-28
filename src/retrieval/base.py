from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class RetrievedDocument:
    """
    Common contract that every retriever (local, web, book, newspaper)
    must return.

    Nothing downstream of retrieval - context aggregation, the prompt
    builder, the Streamlit UI, the metrics panel - should ever depend on
    which retriever produced a result. They only depend on this shape.
    """

    content: str
    source_type: str  # "local" | "web" | "book" | "newspaper"
    source_name: str
    source_url: Optional[str] = None
    score: Optional[float] = None
    date: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)