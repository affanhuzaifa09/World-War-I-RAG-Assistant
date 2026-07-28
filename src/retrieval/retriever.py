from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.embedding.vector_store import get_vector_store_path


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_vector_store(strategy: str = "recursive"):
    """
    Load the local FAISS vector store directly (not wrapped as a
    LangChain retriever). Callers need full control over search type
    (similarity vs MMR), k, fetch_k, and score exposure - the
    .as_retriever() wrapper cannot offer all of these at once.

    strategy selects which chunking-strategy's index to load - see
    src/embedding/vector_store.py for how each strategy's index is
    built and saved.
    """

    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME
    )

    vector_store = FAISS.load_local(
        folder_path=get_vector_store_path(strategy),
        embeddings=embedding_model,
        allow_dangerous_deserialization=True
    )

    return vector_store


if __name__ == "__main__":

    vector_store = load_vector_store()
    query = "What were the causes of World War I?"

    results = vector_store.similarity_search_with_score(query, k=5)

    print("=" * 60)
    print(f"Query : {query}")
    print("=" * 60)

    for index, (document, score) in enumerate(results, start=1):
        print(f"\nResult {index} (score={score:.4f})")
        print("-" * 40)
        print(document.metadata)
        print()
        print(document.page_content[:500])

    print("\n" + "=" * 60)