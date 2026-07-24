from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.chunking.text_chunker import chunk_documents


VECTOR_DB_PATH = "data/vectorstore"


def create_vector_store():

    chunks = chunk_documents()

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    vector_store.save_local(VECTOR_DB_PATH)

    return vector_store


if __name__ == "__main__":

    vector_store = create_vector_store()

    print("=" * 60)
    print("FAISS Vector Store Created Successfully")
    print(f"Saved Location : {VECTOR_DB_PATH}")
    print("=" * 60)