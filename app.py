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


SOURCE_LABELS = {
    "Local Documents": "local",
    "Wikipedia": "wikipedia",
    "Primary Sources": "book",
    "Trusted Websites": "web",
    "Newspaper Archives": "newspaper",
    "Hybrid Research": "hybrid",
}

CHUNK_STRATEGIES = ["recursive", "sentence", "semantic", "token"]


st.sidebar.header("⚙️ Configuration")

source_label = st.sidebar.radio("Knowledge Source", list(SOURCE_LABELS.keys()))
source = SOURCE_LABELS[source_label]

uses_local_index = source in ("local", "hybrid")

chunk_strategy = st.sidebar.selectbox(
    "Chunk Strategy",
    CHUNK_STRATEGIES,
    disabled=not uses_local_index,
    help="Only 'recursive' has a built vector store today - selecting another will fall back automatically.",
)

search_type = st.sidebar.selectbox(
    "Search Type",
    ["mmr", "similarity"],
    disabled=not uses_local_index,
)

auto_k = st.sidebar.checkbox("Auto k (dynamic)", value=True, disabled=not uses_local_index)
k_override = None
if not auto_k and uses_local_index:
    k_override = st.sidebar.slider("Top-k", min_value=1, max_value=15, value=5)

temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)

st.sidebar.divider()

if st.sidebar.button("🔄 Reset Chat"):
    st.session_state.messages = []
    st.rerun()

if st.session_state.get("messages"):
    export_text = "\n\n".join(
        f"{message['role'].upper()}: {message['content']}"
        for message in st.session_state.messages
    )
    st.sidebar.download_button(
        "⬇️ Export Chat",
        data=export_text,
        file_name="wwi_chat_export.txt",
        mime="text/plain",
    )


@st.cache_resource
def get_vector_store(strategy: str):
    return load_vector_store(strategy)


try:
    vector_store = get_vector_store(chunk_strategy)
except Exception:
    st.sidebar.warning(
        f"No built vector store found for '{chunk_strategy}'. "
        f"Falling back to 'recursive'. Build others with "
        f"`python -m src.embedding.vector_store`."
    )
    vector_store = get_vector_store("recursive")


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                st.markdown("**📚 Sources Used**")

                seen = set()

                for source_info in sources:

                    name = source_info["source_name"]
                    source_type = source_info.get("source_type", "")

                    if name not in seen:
                        st.markdown(f"- **{name}** ({source_type})")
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

        with st.spinner(f"Searching {source_label.lower()} and generating answer..."):

            answer, retrieved_documents, metrics = ask_question(
                question,
                vector_store,
                chat_history,
                source=source,
                search_type=search_type,
                temperature=temperature,
                k_override=k_override,
            )

        st.markdown(answer)

        st.markdown("**📚 Sources Used**")

        unique_sources = []
        seen = set()

        for document in retrieved_documents:

            name = document.source_name
            doc_source_type = document.source_type

            if name not in seen:

                seen.add(name)

                unique_sources.append(
                    {
                        "source_name": name,
                        "source_type": doc_source_type,
                        "source_url": document.source_url,
                    }
                )

                if document.source_url:
                    st.markdown(f"- **{name}** ({doc_source_type}) — [link]({document.source_url})")
                else:
                    st.markdown(f"- **{name}** ({doc_source_type})")

        with st.expander("📊 Retrieval Metrics"):
            st.text(format_metrics(metrics))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": unique_sources
        }
    )