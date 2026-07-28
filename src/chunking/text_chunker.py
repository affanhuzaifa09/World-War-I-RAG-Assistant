import re
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

from src.ingestion.text_loader import load_chapters


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

TOKEN_CHUNK_SIZE = 250     # tokens, not characters - roughly equivalent length to CHUNK_SIZE
TOKEN_CHUNK_OVERLAP = 50

SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


def chunk_recursive(documents: List[Document]) -> List[Document]:
    """
    Splits on a hierarchy of separators (paragraph -> line -> sentence ->
    word) until each chunk fits chunk_size. Fast, no extra dependencies -
    this is the current production default.

    Trade-off: still fixed-size - can occasionally cut a sentence in half
    if no clean separator lines up near the size boundary.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    return text_splitter.split_documents(documents)


def _split_into_sentences(text: str) -> List[str]:
    sentences = SENTENCE_SPLIT_PATTERN.split(text.strip())
    return [sentence for sentence in sentences if sentence]


def chunk_sentence(documents: List[Document], chunk_size: int = CHUNK_SIZE) -> List[Document]:
    """
    Groups whole sentences together up to chunk_size characters. Never
    splits a sentence in half - each chunk is a clean semantic unit.

    Trade-off: chunk sizes vary more than recursive chunking, since
    sentence lengths vary - harder to keep chunk size predictable.
    """

    chunks: List[Document] = []

    for document in documents:

        sentences = _split_into_sentences(document.page_content)

        current_chunk = ""

        for sentence in sentences:

            if current_chunk and len(current_chunk) + len(sentence) + 1 > chunk_size:
                chunks.append(
                    Document(page_content=current_chunk.strip(), metadata=document.metadata)
                )
                current_chunk = sentence
            else:
                current_chunk = f"{current_chunk} {sentence}".strip()

        if current_chunk:
            chunks.append(
                Document(page_content=current_chunk.strip(), metadata=document.metadata)
            )

    return chunks


def chunk_semantic(documents: List[Document]) -> List[Document]:
    """
    Embeds sentences and groups them by embedding similarity - a chunk
    boundary appears where the topic actually shifts, not at a fixed
    character count. Usually the best retrieval quality.

    Trade-off: requires running the embedding model during chunking
    itself - slower and more expensive to build than the other three.
    """

    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_experimental.text_splitter import SemanticChunker

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    text_splitter = SemanticChunker(embedding_model)

    return text_splitter.split_documents(documents)


def chunk_token(documents: List[Document]) -> List[Document]:
    """
    Splits by actual token count (tiktoken) instead of characters.
    Guarantees no chunk exceeds a fixed number of LLM tokens.

    Trade-off: token boundaries ignore sentence/paragraph structure
    entirely - a chunk can start or end mid-sentence.
    """

    text_splitter = TokenTextSplitter(
        chunk_size=TOKEN_CHUNK_SIZE,
        chunk_overlap=TOKEN_CHUNK_OVERLAP
    )

    return text_splitter.split_documents(documents)


CHUNKING_STRATEGIES = {
    "recursive": chunk_recursive,
    "sentence": chunk_sentence,
    "semantic": chunk_semantic,
    "token": chunk_token,
}


def chunk_documents(strategy: str = "recursive") -> List[Document]:

    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(
            f"Unknown chunking strategy: {strategy}. "
            f"Choose from {list(CHUNKING_STRATEGIES.keys())}"
        )

    documents = load_chapters()

    chunker = CHUNKING_STRATEGIES[strategy]

    return chunker(documents)


if __name__ == "__main__":

    for strategy_name in CHUNKING_STRATEGIES:

        print("=" * 60)
        print(f"STRATEGY: {strategy_name}")
        print("=" * 60)

        chunks = chunk_documents(strategy=strategy_name)

        print(f"Total Chunks : {len(chunks)}")
        print("\nFirst Chunk Preview:\n")
        print(chunks[0].page_content[:300])
        print()