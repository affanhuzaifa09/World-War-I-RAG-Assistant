from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.text_loader import load_chapters


def chunk_documents():

    documents = load_chapters()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":

    chunks = chunk_documents()

    print("=" * 60)
    print(f"Total Chunks : {len(chunks)}")
    print("=" * 60)

    print("First Chunk Metadata:")
    print(chunks[0].metadata)

    print("=" * 60)

    print("First Chunk Preview:\n")

    print(chunks[0].page_content[:500])

    print("\n" + "=" * 60)