from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


VECTOR_DB_PATH = "data/vectorstore"


def load_retriever():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.load_local(
        folder_path=VECTOR_DB_PATH,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True
    )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 5}
    )

    return retriever


if __name__ == "__main__":

    retriever = load_retriever()

    query = "What were the causes of World War I?"

    results = retriever.invoke(query)

    print("=" * 60)
    print(f"Query : {query}")
    print("=" * 60)

    for index, document in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("-" * 40)
        print(document.metadata)
        print()
        print(document.page_content[:500])

    print("\n" + "=" * 60)