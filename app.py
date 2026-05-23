import streamlit as st
import tempfile
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

from config import (
    GROQ_API_KEY, LLM_MODEL, EMBEDDING_MODEL,
    CHUNK_SIZE, CHUNK_OVERLAP
)

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="DocuQuery",
    page_icon="📄",
    layout="wide"
)

# ── Session state init ───────────────────────────────────────
# These persist across reruns within the same browser session
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "db" not in st.session_state:
    st.session_state.db = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

# ── Cached loaders (loaded once, reused) ────────────────────
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

@st.cache_resource
def load_llm():
    return ChatGroq(
        model=LLM_MODEL,
        groq_api_key=GROQ_API_KEY,
        temperature=0.2
    )

# ── PDF ingestion ────────────────────────────────────────────
def ingest_pdf(pdf_path, collection_name):
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)

    # In-memory ChromaDB — fresh for each uploaded PDF
    db = Chroma.from_documents(
        documents=chunks,
        embedding=load_embeddings(),
        collection_name=collection_name
    )
    return db, len(chunks)

# ── Query function ───────────────────────────────────────────
PROMPT_TEMPLATE = """
You are a helpful assistant. Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question:
{question}

Answer:
"""

def query_db(db, question):
    # Retrieve top 3 relevant chunks
    retriever = db.as_retriever(search_kwargs={"k": 3})
    sources = retriever.invoke(question)

    # Format chunks into plain text for the prompt
    context = "\n\n".join(doc.page_content for doc in sources)

    # Build and run the chain
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    llm = load_llm()

    prompt_value = prompt.invoke({"context": context, "question": question})
    response = llm.invoke(prompt_value)
    answer = StrOutputParser().invoke(response)

    return answer, sources

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.title("📄 DocuQuery")
    st.caption("AI-powered document Q&A")
    st.divider()

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file:
        # Only re-ingest if it's a new file
        if uploaded_file.name != st.session_state.pdf_name:
            with st.spinner("Processing PDF..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                db, chunk_count = ingest_pdf(
                    tmp_path,
                    collection_name=f"doc_{uploaded_file.name}"
                )
                st.session_state.db = db
                st.session_state.pdf_name = uploaded_file.name
                st.session_state.chat_history = []  # reset chat on new doc
                os.unlink(tmp_path)  # delete temp file

            st.success(f"✅ {chunk_count} chunks indexed")

    if st.session_state.pdf_name:
        st.info(f"📄 {st.session_state.pdf_name}")

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    st.caption("💡 Toggle dark/light: click ⋮ (top right) → Settings")

# ── Main chat area ───────────────────────────────────────────
st.title("Ask your document")

if not st.session_state.db:
    st.info("👈 Upload a PDF from the sidebar to get started.")
else:
    # Render existing chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander("📎 View source chunks"):
                    for i, doc in enumerate(msg["sources"]):
                        page = doc.metadata.get("page", 0) + 1
                        st.caption(f"Chunk {i+1} — Page {page}")
                        st.text(doc.page_content[:300] + "...")

    # Chat input box at bottom
    question = st.chat_input("Ask a question about your document...")

    if question:
        # Show user message
        with st.chat_message("user"):
            st.write(question)
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        # Generate and show answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = query_db(st.session_state.db, question)
            st.write(answer)
            with st.expander("📎 View source chunks"):
                for i, doc in enumerate(sources):
                    page = doc.metadata.get("page", 0) + 1
                    st.caption(f"Chunk {i+1} — Page {page}")
                    st.text(doc.page_content[:300] + "...")

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })