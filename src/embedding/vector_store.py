from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.chunking.text_chunker import chunk_documents


VECTOR_DB_BASE_PATH = "data/vectorstore"


def get_vector_store_path(strategy: str = "recursive") -> str:
    """
    "recursive" keeps using the existing data/vectorstore root path, so
    the already-built production index keeps working with zero migration.

    Every other strategy gets its own subfolder, so multiple strategies
    can be built and compared side by side without overwriting each other.
    """

    if strategy == "recursive":
        return VECTOR_DB_BASE_PATH

    return f"{VECTOR_DB_BASE_PATH}/{strategy}"


def create_vector_store(strategy: str = "recursive"):

    chunks = chunk_documents(strategy=strategy)

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    save_path = get_vector_store_path(strategy)

    vector_store.save_local(save_path)

    return vector_store


if __name__ == "__main__":

    strategy = "recursive"

    vector_store = create_vector_store(strategy=strategy)

    print("=" * 60)
    print("FAISS Vector Store Created Successfully")
    print(f"Strategy        : {strategy}")
    print(f"Saved Location  : {get_vector_store_path(strategy)}")
    print("=" * 60)