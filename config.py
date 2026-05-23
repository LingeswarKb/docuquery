import os
from dotenv import load_dotenv

# Load the .env file so we can use the API key
load_dotenv()

# --- LLM Settings ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "llama-3.1-8b-instant"

# --- Embedding Settings ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- Chunking Settings ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# --- ChromaDB Settings ---
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "docuquery"