from urllib import response

from langchain_google_genai import ChatGoogleGenerativeAI

from src.retrieval.retriever import load_retriever
from src.utils.config import GOOGLE_API_KEY


llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)


def ask_question(question: str, retriever):

    documents = retriever.invoke(question)

    context = "\n\n".join(
        document.page_content for document in documents
    )

    prompt = f"""
You are a World War I research assistant.

Answer ONLY using the provided context.

If the answer is not present, reply:
"I don't have enough information in the provided documents."

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    if isinstance(response.content, list):
            answer = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict) and "text" in item
        )
    else:
        answer = response.content

    return answer, documents


if __name__ == "__main__":

    question = "What were the main causes of World War I?"

    answer, documents = ask_question(question)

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

    for document in documents:
        print(document.metadata)

    print("=" * 60)