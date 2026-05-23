# DocuQuery

**Ask questions about any PDF. Get grounded, source-cited answers.**

DocuQuery is an end-to-end RAG (Retrieval Augmented Generation) pipeline that ingests PDF documents, indexes them in a vector database, and answers natural language questions using only the content of the document — no hallucinations, no guessing.

Built as a reference implementation for developers evaluating embedding + retrieval architectures. Supports both cloud LLM APIs and local models with zero re-engineering.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![LangChain](https://img.shields.io/badge/LangChain-1.3-green?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-orange?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## Features

- **PDF ingestion** — load any PDF, chunk it intelligently with configurable overlap
- **Local embeddings** — `all-MiniLM-L6-v2` via sentence-transformers, runs fully on-device
- **Semantic retrieval** — ChromaDB vector search, top-K relevant chunks per query
- **Grounded answers** — LLM is instructed to answer from context only, refusing to hallucinate
- **Source transparency** — every answer shows the exact chunks it was generated from
- **Chat history** — multi-turn Q&A within a session
- **Swappable LLM backend** — switch between Groq (Llama 3), Gemini, or any local model by changing 3 lines
- **Streamlit UI** — clean browser-based interface with dark/light mode

---

## Architecture

```
INGEST PIPELINE (run once per document)
┌──────────┐    ┌─────────────┐    ┌───────────────┐    ┌────────────┐
│  PDF     │───►│ PyMuPDF     │───►│ Recursive     │───►│ ChromaDB   │
│  File    │    │ Loader      │    │ Text Splitter │    │ (vectors)  │
└──────────┘    └─────────────┘    └───────────────┘    └────────────┘
                                        chunk_size=500
                                        chunk_overlap=50

QUERY PIPELINE (every question)
┌──────────┐    ┌────────────────┐    ┌───────────────┐    ┌──────────┐
│ Question │───►│ Embed question │───►│ ChromaDB top-K│───►│  Grounded│
│          │    │ (local model)  │    │ similarity    │    │  Answer  │
└──────────┘    └────────────────┘    └───────────────┘    └──────────┘
                                               │
                                        ┌──────▼──────┐
                                        │PromptTemplate│
                                        │  + LLM call  │
                                        └─────────────┘
```

---

## Project Structure

```
docuquery/
├── app.py              # Streamlit UI — upload PDF, chat interface, source viewer
├── ingest.py           # CLI — ingest a PDF into ChromaDB
├── query.py            # CLI — query the indexed document
├── config.py           # Central config — models, chunk settings, paths
├── .env                # API keys (not committed)
├── requirements.txt    # Reproducible dependencies
├── chroma_db/          # Persisted vector store (auto-created)
└── data/               # Place test PDFs here
```

---

## Quickstart

### 1. Clone and set up environment

```bash
git clone https://github.com/yourusername/docuquery.git
cd docuquery

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure API keys

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_key_here
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 3. Run the Streamlit UI

```bash
streamlit run app.py
```

Open `http://localhost:8501`, upload any PDF, and start asking questions.

### 4. Or use the CLI

```bash
# Ingest a PDF
python ingest.py data/your_document.pdf

# Query it
python query.py "What are the main findings of this report?"
```

---

## Configuration

All settings are in `config.py`:

```python
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # local, no API key needed
LLM_MODEL       = "llama-3.1-8b-instant"
CHUNK_SIZE      = 500                    # characters per chunk
CHUNK_OVERLAP   = 50                     # overlap between consecutive chunks
CHROMA_DB_PATH  = "./chroma_db"
```

### Swapping the LLM backend

The LLM is initialised in one place. To switch providers, update `config.py` and the `load_llm()` function in `app.py`:

| Provider | Package | Model string |
|---|---|---|
| **Groq** (default) | `langchain-groq` | `llama-3.1-8b-instant` |
| **Google Gemini** | `langchain-google-genai` | `gemini-1.5-flash` |
| **Ollama (local)** | `langchain-ollama` | `llama3`, `mistral`, etc. |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Orchestration** | LangChain (LCEL) |
| **Embeddings** | sentence-transformers (`all-MiniLM-L6-v2`) |
| **Vector store** | ChromaDB |
| **LLM** | Groq API (Llama 3.1) |
| **PDF parsing** | PyMuPDF |
| **UI** | Streamlit |
| **Config** | python-dotenv |

---

## Design Decisions

**Why local embeddings?**
`all-MiniLM-L6-v2` produces 384-dimensional vectors, runs on CPU, and requires no API key or network call. For most document Q&A tasks, it matches or exceeds cloud embedding quality at zero cost.

**Why ChromaDB?**
For a single-user, local-first use case, ChromaDB is the right default — zero infrastructure, persists to disk, and integrates natively with LangChain. For production multi-tenant deployments, this layer swaps to Pinecone, Weaviate, or AlloyDB pgvector on GCP without changing any other code.

**Why chunk overlap?**
An answer that spans two chunk boundaries would be split across them without overlap, potentially missing retrieval. 50-character overlap ensures boundary content is always represented in at least one chunk.

**Why temperature=0.2?**
Document Q&A is a factual retrieval task. Low temperature makes the LLM deterministic and grounded. Higher temperature introduces creativity — appropriate for generation tasks, not for accurate document Q&A.

---

## Limitations

- Single document per session in the UI (by design — switching PDFs resets the session)
- No authentication or multi-user support
- ChromaDB is not suited for >1M vectors — use a managed vector DB for scale
- Retrieval quality depends on chunk size tuning per document type

---

## License

MIT
