"""All settings in one place. Change values here or in your .env file."""
import os

from dotenv import load_dotenv

load_dotenv()

# Claude model used to write the final answer
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

# Free, local embedding model (downloads once, ~90 MB, then runs offline)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Where ChromaDB saves the vector database on disk
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION_NAME = "documents"

# Chunking: how big each piece of text is, and how much neighbours overlap
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval: how many chunks to send to Claude, and the lowest similarity we accept
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.2"))
