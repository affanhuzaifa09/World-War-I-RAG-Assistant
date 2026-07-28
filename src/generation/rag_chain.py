import time

from langchain_google_genai import ChatGoogleGenerativeAI

from src.conversation.condense import condense_question
from src.evaluation.metrics import QueryMetrics, compute_average_score, format_metrics
from src.prompts.rag_prompt import build_prompt
from src.retrieval.local.dynamic_k import determine_k
from src.retrieval.local.faiss_retriever import get_local_documents
from src.retrieval.retriever import EMBEDDING_MODEL_NAME, load_vector_store
from src.utils.config import GOOGLE_API_KEY


llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)


def ask_question(
    question: str,
    vector_store,
    chat_history=None,
    search_type: str = "mmr",
    metadata_filter=None,
):

    if chat_history is None:
        chat_history = []

    total_start = time.perf_counter()

    standalone_question = condense_question(llm, question, chat_history)

    k = determine_k(standalone_question)

    retrieval_start = time.perf_counter()

    retrieved_documents = get_local_documents(
        standalone_question,
        vector_store=vector_store,
        k=k,
        search_type=search_type,
        metadata_filter=metadata_filter,
    )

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
        search_type=search_type,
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
    print("SOURCES")
    print("=" * 60)
    for document in retrieved_documents:
        print(f"  {document.source_name} ({document.source_type})")
    print("\n" + "=" * 60)
    print("METRICS")
    print("=" * 60)
    print(format_metrics(metrics))
    print("=" * 60)