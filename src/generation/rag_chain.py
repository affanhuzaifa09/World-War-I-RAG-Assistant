import time

from src.conversation.condense import condense_question
from src.evaluation.metrics import QueryMetrics, compute_average_score, format_metrics
from src.generation.llm_factory import get_llm
from src.prompts.rag_prompt import build_prompt
from src.retrieval.local.dynamic_k import determine_k
from src.retrieval.orchestrator import get_documents, get_hybrid_documents
from src.retrieval.retriever import EMBEDDING_MODEL_NAME, load_vector_store


def ask_question(
    question: str,
    vector_store,
    chat_history=None,
    source: str = "local",
    search_type: str = "mmr",
    metadata_filter=None,
    temperature: float = 0.0,
    k_override=None,
):

    if chat_history is None:
        chat_history = []

    llm = get_llm(temperature)

    total_start = time.perf_counter()

    standalone_question = condense_question(llm, question, chat_history)

    retrieval_start = time.perf_counter()

    if source == "hybrid":

        retrieved_documents = get_hybrid_documents(
            standalone_question,
            vector_store=vector_store,
        )
        k = len(retrieved_documents)

    elif source == "local":

        k = k_override if k_override is not None else determine_k(standalone_question)

        retrieved_documents = get_documents(
            "local",
            standalone_question,
            vector_store=vector_store,
            k=k,
            search_type=search_type,
            metadata_filter=metadata_filter,
        )

    else:

        retrieved_documents = get_documents(source, standalone_question, vector_store=vector_store)
        k = len(retrieved_documents)

    retrieval_time_ms = (time.perf_counter() - retrieval_start) * 1000

    prompt = build_prompt(question, retrieved_documents)

    generation_start = time.perf_counter()

    response = llm.invoke(prompt)

    generation_time_ms = (time.perf_counter() - generation_start) * 1000

    if isinstance(response.content, list):
            answer = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict) and "text" in item
        )
    else:
        answer = response.content

    total_time_ms = (time.perf_counter() - total_start) * 1000

    metrics = QueryMetrics(
        embedding_model=EMBEDDING_MODEL_NAME,
        search_type=search_type if source == "local" else source,
        k_used=k,
        num_chunks_retrieved=len(retrieved_documents),
        retrieval_time_ms=retrieval_time_ms,
        generation_time_ms=generation_time_ms,
        total_time_ms=total_time_ms,
        average_similarity_score=compute_average_score(retrieved_documents),
        chat_history_turns=len(chat_history) // 2,
    )

    return answer, retrieved_documents, metrics


if __name__ == "__main__":

    vector_store = load_vector_store()
    chat_history = []

    question = "What were the main causes of World War I?"
    answer, retrieved_documents, metrics = ask_question(question, vector_store, chat_history)

    print("=" * 60)
    print("QUESTION")
    print("=" * 60)
    print(question)
    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(answer)
    print("\n" + "=" * 60)
    print("METRICS")
    print("=" * 60)
    print(format_metrics(metrics))
    print("=" * 60)