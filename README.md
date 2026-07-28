# 📚 World War I Research Assistant

A production-inspired, multi-source Retrieval-Augmented Generation (RAG) system that answers questions about **World War I** by retrieving from local documents, trusted websites, historical books, and newspaper archives — combining results into grounded, cited answers using Google's Gemini LLM.

**🔗 Live app:** [world-war-i-rag-assistant-sk.streamlit.app](https://world-war-i-rag-assistant-sk.streamlit.app/)

---

## 🚀 Features

**Core RAG**
- 📄 Document loading, configurable chunking (recursive / sentence / semantic / token)
- 🔍 Semantic search using FAISS, with MMR or similarity search
- 🎯 Dynamic top-k retrieval based on query type (broad vs. narrow questions)
- 🎚️ Metadata filtering support
- 🤖 AI-generated answers using Google Gemini, with strict grounding and anti-fabrication rules
- 💬 Conversational memory — follow-up questions are rewritten into standalone queries using chat history before retrieval

**Multi-Source Retrieval**
- 🏠 **Local Documents** — FAISS vector search over the WWI corpus
- 🌐 **Trusted Websites** — Britannica, National Archives, Imperial War Museums, Library of Congress, and other vetted domains only (never the open web)
- 📖 **Historical Books** — Project Gutenberg, via the Gutendex catalog API
- 📰 **Newspaper Archives** — Chronicling America (Library of Congress), scoped to the WWI era (1914–1918)
- 🔀 **Hybrid Research** — merges all sources via round-robin interleaving, so no single source dominates the answer

**Explainability & Evaluation**
- 📚 Per-answer source attribution with clickable links
- 📊 Live retrieval metrics: retrieval time, generation time, total response time, chunk count, embedding model, average similarity score
- 🧩 Every retriever conforms to a shared `RetrievedDocument` contract — the prompt builder, UI, and metrics layer never need to know which source produced a result

**Interface**
- 🎛️ Sidebar controls: Knowledge Source, Chunk Strategy, Search Type, Top-k (auto or manual), Temperature
- 🔄 Reset Chat / ⬇️ Export Chat
- ⚡ Cached vector store and LLM clients for fast repeated queries

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.10+ |
| LLM | Google Gemini (`gemini-3.1-flash-lite`) |
| Framework | LangChain |
| Vector Database | FAISS |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Web Search | DuckDuckGo (`ddgs`), trusted-domain restricted |
| Book Retrieval | Project Gutenberg via Gutendex API |
| Newspaper Retrieval | Library of Congress Chronicling America collection |
| UI | Streamlit |
| Deployment | Streamlit Community Cloud |
| Environment | python-dotenv (local) / Streamlit Secrets (deployed) |

---

## ⚙️ Architecture

```text
                         ┌──────────────────────────────┐
                         │        Streamlit UI          │
                         │  Source / Chunking / Search   │
                         │  Type / Top-k / Temperature   │
                         └──────────────┬───────────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │      Query Orchestrator      │
                         └──────────────┬───────────────┘
                                        │
        ┌───────────────┬──────────────┼──────────────┬───────────────┐
        ▼                ▼              ▼              ▼               ▼
   Local (FAISS)     Trusted Web     Historical      Newspaper      Hybrid
                                      Books           Archives      (round-robin
                                                                     merge across
                                                                     all sources)
        │                │              │              │               │
        └────────────────┴──────┬───────┴──────────────┴───────────────┘
                                 ▼
                  Shared RetrievedDocument contract
              (content, source_type, source_name, source_url,
                        score, date, metadata)
                                 ▼
                    Prompt Builder (citation-aware,
                    strict grounding, anti-fabrication)
                                 ▼
                          Google Gemini LLM
                                 ▼
              Answer + Citations + Source Links + Metrics
```

Every retriever — regardless of source — returns the same `RetrievedDocument` shape. This means the prompt builder, the UI, and the metrics layer are entirely source-agnostic: adding a fifth source in the future requires no changes anywhere downstream of retrieval.

---

## 📂 Project Structure

```text
worldwar_rag/
│
├── app.py
├── requirements.txt
├── .env                        # local only, gitignored
├── .gitignore
│
├── data/
│   ├── raw/chapters/            # source corpus
│   └── vectorstore/              # FAISS index (committed - required for deployment)
│
├── src/
│   ├── ingestion/                # document loading
│   ├── chunking/                 # recursive / sentence / semantic / token strategies
│   ├── embedding/                 # vector store creation
│   ├── conversation/              # follow-up question condensing
│   ├── prompts/                   # citation-aware, grounded prompt building
│   ├── evaluation/                # QueryMetrics, retrieval/generation timing
│   ├── generation/
│   │   ├── rag_chain.py           # orchestrates condense -> retrieve -> prompt -> generate
│   │   └── llm_factory.py         # cached LLM instances per temperature
│   ├── retrieval/
│   │   ├── base.py                # RetrievedDocument contract
│   │   ├── retriever.py           # FAISS vector store loading
│   │   ├── orchestrator.py        # source dispatch + hybrid merge
│   │   ├── query_utils.py         # keyword extraction for external APIs
│   │   ├── local/                 # FAISS retriever + dynamic-k heuristic
│   │   ├── web/                   # trusted-domain web search
│   │   ├── books/                 # Project Gutenberg / Gutendex
│   │   └── newspapers/            # Chronicling America
│   └── utils/
│       └── config.py              # API key loading (.env or Streamlit Secrets)
│
└── README.md
```

---

## 📦 Local Installation

```bash
git clone https://github.com/affanhuzaifa09/World-War-I-RAG-Assistant.git
cd World-War-I-RAG-Assistant
python -m venv venv
```

**Windows:** `venv\Scripts\activate`
**Linux / macOS:** `source venv/bin/activate`

```bash
pip install -r requirements.txt
```

## 🔑 Configuration

Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=YOUR_API_KEY
```

*(On Streamlit Community Cloud, this is set instead via the app's Secrets manager — see Deployment below.)*

## ▶️ Build the Vector Store

```bash
python -m src.embedding.vector_store
```
This builds the `recursive`-strategy FAISS index at `data/vectorstore/`. To compare chunking strategies:
```bash
python -m src.chunking.text_chunker
```

## ▶️ Run Locally

```bash
streamlit run app.py
```

---

## ☁️ Deployment

Deployed on **Streamlit Community Cloud**, pointing at this repository's `main` branch and `app.py`. Two things required for a successful deployment beyond a normal `git push`:

1. `data/vectorstore/` must be committed to the repository (not gitignored) — the deployed instance has no way to build the index itself.
2. `GOOGLE_API_KEY` is set via Streamlit's **Secrets** manager, not a committed `.env` file — `config.py` falls back to `st.secrets` automatically when no local `.env` is found.

---

## 💬 Example Queries

- When and how did World War I start?
- Why did the United States enter World War I?
- List the countries involved in World War I
- Summarize the causes of World War I (try comparing **Local Documents** vs. **Hybrid Research** for this one)
- What treaty ended the war? *(try asking "what treaty ended it?" as a follow-up)*

---

## 🎯 Learning Objectives

This project demonstrates practical, production-oriented implementation of:
- Retrieval-Augmented Generation (RAG) architecture
- Multi-source, source-agnostic retrieval design via a shared contract
- Configurable chunking strategy comparison (recursive / sentence / semantic / token)
- Advanced retrieval: MMR vs. similarity search, dynamic-k, metadata filtering
- Conversational memory with history-aware query rewriting
- Citation-aware, grounded prompt engineering with anti-fabrication rules
- Retrieval evaluation and performance instrumentation
- Working with external, real-world APIs (DuckDuckGo, Gutendex, Library of Congress) — including handling API deprecations, silent parameter mismatches, and rate limits
- Streamlit application development and cloud deployment

---

## 🚀 Possible Future Improvements

- Passage-level (not book/article-level) retrieval for Books and Newspapers, via full-text download and per-query chunking
- Re-ranking within Hybrid mode using a cross-encoder, in addition to round-robin merging
- Persisted per-message metrics history in the UI
- Migration off deprecated `langchain-community` embeddings to `langchain-huggingface`

---

## 👨‍💻 Author

**Affan Huzaifa**
GitHub: [github.com/affanhuzaifa09](https://github.com/affanhuzaifa09)

---

## ⭐ If you found this project useful

Please consider giving the repository a ⭐ on GitHub.