from typing import List

from src.retrieval.base import RetrievedDocument


SYSTEM_INSTRUCTIONS = """You are a World War I research assistant.

Follow these rules strictly:

1. Answer ONLY using the information given in the Context section below.
2. Never use outside knowledge, even if you are confident it is correct.
3. If the Context contains a partial answer, answer with what is available and clearly state what is missing.
4. If the Context contains no relevant information at all, reply exactly:
   "I don't have enough information in the provided documents."
5. When you state a fact, reference which source it came from, using the
   source labels shown in the Context (for example: "According to Chapter 4...").
6. Do not invent sources, dates, or names that are not present in the Context.
7. When both Wikipedia and Primary Source evidence are present, briefly
   distinguish them (for example: "According to Wikipedia... A primary
   source account describes..."). When only one source type is present,
   answer naturally without forcing an unnecessary comparison.
"""


def format_context(documents: List[RetrievedDocument]) -> str:
    """
    Turn retrieved documents into a labeled context block so the LLM
    can cite sources by name.

    Each chunk is prefixed with its source label. This works identically
    for local, web, primary source, newspaper, or Wikipedia documents
    because it only depends on the RetrievedDocument contract, never on
    which retriever produced it.
    """

    formatted_chunks = []

    for document in documents:
        formatted_chunks.append(
            f"[Source: {document.source_name} ({document.source_type})]\n{document.content}"
        )

    return "\n\n".join(formatted_chunks)


def build_prompt(question: str, documents: List[RetrievedDocument]) -> str:
    """
    Assemble the full prompt sent to the LLM: system instructions,
    labeled context, then the user's question.
    """

    context = format_context(documents)

    prompt = f"""{SYSTEM_INSTRUCTIONS}

Context:
{context}

Question:
{question}

Answer:
"""

    return prompt