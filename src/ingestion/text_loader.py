from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document


DATA_DIRECTORY = Path("data/raw/chapters")


def load_chapters() -> list[Document]:
    """
    Load all chapter text files as LangChain Documents.
    """

    documents = []

    chapter_files = sorted(
    DATA_DIRECTORY.glob("*.txt"),
    key=lambda file: int(file.stem.split()[-1])
)

    if not chapter_files:
        raise FileNotFoundError(
            f"No text files found inside '{DATA_DIRECTORY}'."
        )

    for file_path in chapter_files:

        loader = TextLoader(
            str(file_path),
            encoding="utf-8"
        )

        loaded_document = loader.load()[0]

        loaded_document.metadata = {
            "source": file_path.name,
            "chapter": file_path.stem
        }

        documents.append(loaded_document)

    return documents


if __name__ == "__main__":

    documents = load_chapters()

    print("=" * 60)
    print(f"Documents Loaded : {len(documents)}")
    print("=" * 60)

    for document in documents:
        print(document.metadata)

    print("=" * 60)