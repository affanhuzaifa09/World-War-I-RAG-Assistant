import os

from dotenv import load_dotenv

load_dotenv()


def _get_google_api_key() -> str:
    """
    Read GOOGLE_API_KEY from a local .env file first. Falls back to
    Streamlit's secrets manager when deployed on Streamlit Community
    Cloud, which has no .env file - secrets are injected via
    st.secrets instead.
    """

    api_key = os.getenv("GOOGLE_API_KEY")

    if api_key:
        return api_key

    try:
        import streamlit as st
        return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        raise ValueError(
            "GOOGLE_API_KEY not found. Set it in a local .env file, "
            "or in Streamlit's Secrets manager if deployed."
        )


GOOGLE_API_KEY = _get_google_api_key()