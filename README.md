# 📚 World War I Research Assistant

An AI-powered Research Assistant that answers questions about **World War I** using **Retrieval-Augmented Generation (RAG)**. The application combines semantic search with Google's Gemini LLM to generate accurate, context-aware responses from historical documents.

---

## 🚀 Features

- 📄 Load World War I documents
- ✂️ Automatic document chunking
- 🔍 Semantic search using FAISS
- 🤖 AI-generated answers using Google Gemini
- 💬 ChatGPT-like Streamlit interface
- 📚 Source attribution for every response
- ⚡ Cached retriever for faster responses
- 🧩 Modular and scalable project structure

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python 3.10+ |
| LLM | Google Gemini |
| Framework | LangChain |
| Vector Database | FAISS |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| UI | Streamlit |
| Environment | python-dotenv |

---

# 📂 Project Structure

```text
worldwar_rag/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
│
├── data
│   ├── raw
│   │   └── chapters
│   │       ├── chapter 1.txt
│   │       ├── chapter 2.txt
│   │       └── ...
│   │
│   └── vectorstore
│       ├── index.faiss
│       └── index.pkl
│
├── src
│   ├── ingestion
│   │   └── text_loader.py
│   │
│   ├── chunking
│   │   └── text_chunker.py
│   │
│   ├── embedding
│   │   └── vector_store.py
│   │
│   ├── retrieval
│   │   └── retriever.py
│   │
│   ├── generation
│   │   └── rag_chain.py
│   │
│   └── utils
│       └── config.py
│
└── README.md
```

---

# ⚙️ How It Works

```
Historical Documents
        │
        ▼
Document Loader
        │
        ▼
Text Chunking
        │
        ▼
Sentence Transformer Embeddings
        │
        ▼
FAISS Vector Database
        │
        ▼
User Question
        │
        ▼
Semantic Retrieval
        │
        ▼
Google Gemini
        │
        ▼
Final Answer + Sources
```

---

# 📦 Installation

Clone the repository

```bash
git clone https://github.com/affanhuzaifa09/World-War-I-RAG-Assistant.git
```

Move into the project

```bash
cd World-War-I-RAG-Assistant
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Configure API Key

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=YOUR_API_KEY
```

---

# ▶️ Build the Vector Database

Run the embedding script:

```bash
python -m src.embedding.vector_store
```

This creates:

```
data/vectorstore/
```

---

# ▶️ Launch the Application

```bash
streamlit run app.py
```

---

# 💬 Example Queries

- How did World War I start?
- Who was Archduke Franz Ferdinand?
- What caused the July Crisis?
- Why did the United States enter World War I?
- Explain trench warfare.
- Summarize World War I in bullet points.
- What was the Treaty of Versailles?

---

# 📸 Screenshots

## Chat Interface

> *(Add a screenshot of your Streamlit application here.)*

Example:

```
📚 World War I Research Assistant

👤 How did WW1 start?

🤖 The assassination of Archduke Franz Ferdinand...

📚 Sources
• Chapter 4
• Chapter 5
```

---

# 📌 Current Features (Phase 1)

- ✅ Document Loading
- ✅ Recursive Text Chunking
- ✅ Sentence Transformer Embeddings
- ✅ FAISS Vector Store
- ✅ Semantic Retrieval
- ✅ Google Gemini Integration
- ✅ Streamlit Chat Interface
- ✅ Chat History
- ✅ Source Attribution
- ✅ Cached Retriever

---

# 🚀 Future Improvements (Phase 2)

- Conversational Memory
- Multi-turn Question Answering
- Better Prompt Engineering
- Hybrid Search
- MMR Retrieval
- Re-ranking
- Streaming Responses
- Chat Export
- Retrieval Metrics
- Docker Support
- Cloud Deployment

---

# 🎯 Learning Objectives

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- LangChain
- Vector Databases
- Semantic Search
- Prompt Engineering
- Information Retrieval
- Streamlit Application Development

---

# 📚 Resources

- LangChain
- Google Gemini API
- FAISS
- Sentence Transformers
- Streamlit

---

# 👨‍💻 Author

**Affan Huzaifa**

GitHub: https://github.com/affanhuzaifa09

---

# ⭐ If you found this project useful

Please consider giving the repository a ⭐ on GitHub.