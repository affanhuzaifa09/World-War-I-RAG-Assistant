# 📚 World War I Research Assistant
### Historical Event Analyst — RAG Project

A Retrieval-Augmented Generation system that answers questions about **World War I** by cross-referencing Wikipedia, Project Gutenberg primary sources, and additional retrieval sources — combining results into grounded, cited, source-attributed answers using Google's Gemini LLM.

**🔗 Live app:** [world-war-i-rag-assistant-sk.streamlit.app](https://world-war-i-rag-assistant-sk.streamlit.app/)

> The original assignment required a dual-source Historical Event Analyst using Wikipedia and Project Gutenberg. This project implements those requirements as its foundation, and extends them with additional retrieval sources, configurable retrieval strategies, conversation memory, evaluation tooling, and a modular architecture suitable for future expansion.

---

## ✅ Sprint Requirements (Core Assignment)

| Requirement | Status | Implementation |
|---|---|---|
| Wikipedia article retrieval | ✅ | `src/retrieval/wikipedia/wikipedia_retriever.py` — live Wikipedia REST API search + summary fetch |
| Project Gutenberg primary sources | ✅ | `src/retrieval/books/book_retriever.py` — Gutendex catalog API, `source_type="primary_source"` |
| Unified retrieval across both source types | ✅ | Both conform to the shared `RetrievedDocument` contract (`src/retrieval/base.py`); the Query Orchestrator dispatches to either or merges both in Hybrid mode |
| Source-type metadata preserved per chunk | ✅ | Every result carries `source_type`, `source_name`, `source_url`; shown in the UI and passed to the LLM prompt |
| Generation distinguishes secondary vs. primary evidence | ✅ | Prompt explicitly instructs: *"When both Wikipedia and Primary Source evidence are present, briefly distinguish them"* — verified live, e.g. *"Wikipedia sources provide slightly different phrasing: the Wikipedia entry for 'Gavrilo Princip' states..."* |
| Cross-document comparison questions | ✅ | Tested live with the sprint's own example question style ("How does the primary source account differ from the Wikipedia summary?") — correctly answers when evidence supports a comparison, and correctly declines when it doesn't, rather than fabricating one |
| Grounded answers, no hallucination | ✅ | Strict grounding + anti-fabrication rules in `src/prompts/rag_prompt.py`; verified under direct pressure (e.g. explicitly asked to "do a web search" while grounding rules correctly refused) |
| Source attribution (title + type + link) | ✅ | "Sources Used" section under every answer |
| Streamlit chat interface with history | ✅ | `app.py` — session-state chat, sidebar configuration |
| Sidebar source filter (All / Wikipedia / Primary Sources) | ✅ | Knowledge Source radio selector, extended to 6 total sources |
| Public deployment | ✅ | Streamlit Community Cloud, secrets-managed API key |

---

## 🚀 Additional Enhancements (Beyond the Sprint)

Built on top of the sprint foundation, using the same shared `RetrievedDocument` contract so every addition required zero changes to already-working code:

- **Local Documents** — FAISS vector search over a dedicated 15-chapter WWI corpus
- **Trusted Websites** — Britannica, National Archives, Imperial War Museums, Library of Congress, and other vetted domains only (never the open web)
- **Newspaper Archives** — Chronicling America (Library of Congress), scoped to the WWI era (1914–1918)
- **Hybrid Research** — merges all five sources via round-robin interleaving, so no single source dominates the answer
- **Configurable chunking strategies** — recursive / sentence / semantic / token, compared on real chunk-count metrics
- **Advanced retrieval** — MMR vs. similarity search, dynamic top-k based on query type, metadata filtering
- **Conversational memory** — follow-up questions rewritten into standalone queries using chat history, scoped to retrieval only (not generation) to preserve grounding
- **Retrieval evaluation** — live metrics panel: retrieval time, generation time, chunk count, embedding model, average similarity score
- **Reset Chat / Export Chat**
- **Modular, source-agnostic architecture** — adding a new retrieval source requires no changes to the prompt builder, UI, or metrics layer

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.10+ |
| LLM | Google Gemini (`gemini-3.1-flash-lite`) |
| Framework | LangChain |
| Vector Database | FAISS |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Wikipedia | Wikipedia REST API |
| Primary Sources | Project Gutenberg via Gutendex API |
| Web Search | DuckDuckGo (`ddgs`), trusted-domain restricted |
| Newspaper Retrieval | Library of Congress Chronicling America collection |
| UI | Streamlit |
| Deployment | Streamlit Community Cloud |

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
   ┌──────────┬──────────┬─────────────┼─────────────┬──────────────┐
   ▼          ▼          ▼             ▼             ▼               ▼
 Local     Wikipedia  Primary      Trusted Web    Newspaper       Hybrid
(FAISS)               Sources                      Archives    (round-robin
                     (Gutenberg)                                merge across
                                                                 all sources)
   │          │          │             │             │               │
   └──────────┴──────────┴──────┬──────┴─────────────┴───────────────┘
                                 ▼
                  Shared RetrievedDocument contract
        (content, source_type, source_name, source_url, score, date, metadata)
                                 ▼
                Prompt Builder (citation-aware, source-type-aware,
                     strict grounding, anti-fabrication)
                                 ▼
                          Google Gemini LLM
                                 ▼
              Answer + Source-Type-Distinguished Citations + Metrics
```

---

## 📂 Project Structure

```text
worldwar_rag/
├── app.py
├── requirements.txt
├── data/
│   ├── raw/chapters/
│   └── vectorstore/                # committed - required for deployment
├── src/
│   ├── ingestion/ · chunking/ · embedding/
│   ├── conversation/                # follow-up question condensing
│   ├── prompts/                     # grounded, source-aware prompt building
│   ├── evaluation/                  # retrieval/generation metrics
│   ├── generation/
│   │   ├── rag_chain.py             # condense -> retrieve -> prompt -> generate
│   │   └── llm_factory.py
│   ├── retrieval/
│   │   ├── base.py                  # RetrievedDocument contract
│   │   ├── retriever.py · orchestrator.py · query_utils.py
│   │   ├── local/                   # FAISS + dynamic-k
│   │   ├── wikipedia/               # sprint requirement
│   │   ├── books/                   # sprint requirement (Project Gutenberg)
│   │   ├── web/                     # enhancement
│   │   └── newspapers/              # enhancement
│   └── utils/config.py
└── README.md
```

---

## 📦 Local Installation

```bash
git clone https://github.com/affanhuzaifa09/World-War-I-RAG-Assistant.git
cd World-War-I-RAG-Assistant
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

Create a `.env` file:
```env
GOOGLE_API_KEY=YOUR_API_KEY
```

Build the vector store, then run:
```bash
python -m src.embedding.vector_store
streamlit run app.py
```

---

## ☁️ Deployment

Deployed on **Streamlit Community Cloud**. `data/vectorstore/` is committed to the repo (required — the deployed instance can't build it itself), and `GOOGLE_API_KEY` is set via Streamlit's Secrets manager rather than a committed `.env` file.

---

## 💬 Example Queries (including sprint-style comparisons)

- What were the main causes of World War I?
- How does the primary source account differ from the Wikipedia summary?
- Based on all retrieved evidence, what was the most significant cause of the event?
- What treaty ended the war? *(try as a follow-up: "what treaty ended it?")*

---

## 🎯 Learning Objectives

- Dual-source (and multi-source) RAG with source-type-aware generation
- Cross-document comparison question handling, including correctly declining unsupported comparisons
- Retrieval-Augmented Generation architecture, source-agnostic by design
- Configurable chunking, advanced retrieval (MMR, dynamic-k, metadata filtering)
- Conversational memory, grounded prompt engineering, retrieval evaluation
- Working with real external APIs (Wikipedia, Gutendex, Library of Congress) — including handling deprecations, required headers, and silent parameter mismatches
- Streamlit deployment and cloud secrets management

---

## 👨‍💻 Author

**Affan Huzaifa**
GitHub: [github.com/affanhuzaifa09](https://github.com/affanhuzaifa09)

---

## ⭐ If you found this project useful

Please consider giving the repository a ⭐ on GitHub.