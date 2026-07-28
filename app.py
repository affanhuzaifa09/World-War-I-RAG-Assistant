import streamlit as st

from src.evaluation.metrics import format_metrics
from src.generation.rag_chain import ask_question
from src.retrieval.retriever import load_vector_store


st.set_page_config(
    page_title="World War I Research Assistant",
    page_icon="📚",
    layout="centered"
)

st.title("📚 World War I Research Assistant")
st.write(
    "Ask questions about World War I using Retrieval-Augmented Generation (RAG)."
)


@st.cache_resource
def get_vector_store():
    return load_vector_store()


vector_store = get_vector_store()


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                st.markdown("**📚 Sources**")

                seen = set()

                for source in sources:

                    name = source["source_name"]
                    file = source["metadata"].get("source", "")

                    if name not in seen:
                        st.markdown(f"- **{name}** ({file})")
                        seen.add(name)


question = st.chat_input("Ask a question about World War I...")


if question:

    chat_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m["role"] in ("user", "assistant")
    ]

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            answer, retrieved_documents, metrics = ask_question(question, vector_store, chat_history)

        st.markdown(answer)

        st.markdown("**📚 Sources**")

        unique_sources = []
        seen = set()

        for document in retrieved_documents:

            name = document.source_name
            file = document.metadata.get("source", "")

            if name not in seen:

                seen.add(name)

                unique_sources.append(
                    {
                        "source_name": name,
                        "metadata": document.metadata
                    }
                )

                st.markdown(f"- **{name}** ({file})")

        with st.expander("📊 Retrieval Metrics"):
            st.text(format_metrics(metrics))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": unique_sources
        }
    )