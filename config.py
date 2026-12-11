"""Central configuration. Everything can be overridden through environment variables or a .env file."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# ---- storage -------------------------------------------------------------
DATA_DIR = ROOT / "data" / "guidelines"          # drop your PDFs here
STORE_DIR = ROOT / "data" / "store"              # built by ingest.py
CHROMA_DIR = STORE_DIR / "chroma"
CHUNKS_FILE = STORE_DIR / "chunks.jsonl"         # same chunks, used for BM25
COLLECTION = "clinical_guidelines"

# ---- retrieval -----------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
# If the best cosine similarity is below this, the agent is told nothing relevant was found
# and must abstain. Tune it on your own corpus with the eval set.
MIN_VECTOR_SCORE = float(os.getenv("MIN_VECTOR_SCORE", "0.40"))

# ---- LLM -----------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()      # "groq" or "gemini"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "4"))

# ---- external APIs (used by mcp_server.py) --------------------------------
HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "20"))
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")     # optional, raises PubMed rate limit
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "")         # optional, polite identification
OPENFDA_API_KEY = os.getenv("OPENFDA_API_KEY", "")  # optional


def get_llm(temperature: float = 0.0):
    """Return a LangChain chat model for the configured provider."""
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=GROQ_MODEL, temperature=temperature)
    if LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=temperature)
    raise ValueError(f"Unknown LLM_PROVIDER '{LLM_PROVIDER}' (use 'groq' or 'gemini')")


def get_embeddings():
    """Local embedding model, no API key needed."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
