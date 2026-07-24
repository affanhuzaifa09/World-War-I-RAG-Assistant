import streamlit as st

from src.generation.rag_chain import ask_question
from src.retrieval.retriever import load_retriever


# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="World War I Research Assistant",
    page_icon="📚",
    layout="centered"
)

st.title("📚 World War I Research Assistant")
st.write(
    "Ask questions about World War I using Retrieval-Augmented Generation (RAG)."
)

# ----------------------------
# Load Retriever Once
# ----------------------------
@st.cache_resource
def get_retriever():
    return load_retriever()


retriever = get_retriever()


# ----------------------------
# Session State
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# ----------------------------
# Display Previous Chat
# ----------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                st.markdown("**📚 Sources**")

                seen = set()

                for source in sources:

                    chapter = source["chapter"]
                    file = source["source"]

                    if chapter not in seen:
                        st.markdown(f"- **{chapter}** ({file})")
                        seen.add(chapter)


# ----------------------------
# Chat Input
# ----------------------------
question = st.chat_input("Ask a question about World War I...")


if question:

    # Store User Message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Assistant Response
    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            answer, documents = ask_question(question, retriever)

        st.markdown(answer)

        st.markdown("**📚 Sources**")

        unique_sources = []
        seen = set()

        for document in documents:

            chapter = document.metadata["chapter"]
            source = document.metadata["source"]

            if chapter not in seen:

                seen.add(chapter)

                unique_sources.append(
                    {
                        "chapter": chapter,
                        "source": source
                    }
                )

                st.markdown(f"- **{chapter}** ({source})")

    # Store Assistant Message
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": unique_sources
        }
    )