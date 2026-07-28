from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI

from src.utils.config import GOOGLE_API_KEY


MODEL_NAME = "gemini-3.1-flash-lite"


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """
    One cached LLM instance per distinct temperature value, instead of
    creating a new client on every query - the sidebar makes temperature
    runtime-configurable, but the client itself is cheap to reuse.
    """

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=GOOGLE_API_KEY,
        temperature=temperature,
    )