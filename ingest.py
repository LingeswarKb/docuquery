import sys
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import COLLECTION_NAME, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, CHROMA_DB_PATH

def ingest_pdf(pdf_path: str):
    print(f"\n Loading PDF: {pdf_path}")

    # Step 1: Load the PDF
    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()
    print(f" Pages loaded: {len(documents)}")

    # Step 2: Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    print(f" Chunks created: {len(chunks)}")

# Step 3: Load the embedding model
    print(f"\n Loading embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Step 4: Store chunks + embeddings in ChromaDB
    print(" Storing in ChromaDB...")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH,
        collection_name=COLLECTION_NAME
    )

    print(f"\n Done! {len(chunks)} chunks stored in ChromaDB.")
    print(f" Database saved at: {CHROMA_DB_PATH}")
    return db

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    ingest_pdf(pdf_path)
