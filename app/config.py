import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def get_config_value(key: str, default: str = "") -> str:
    """Read a configuration value from os.environ, falling back to st.secrets."""
    value = os.environ.get(key, "").strip()
    if value:
        return value

    try:
        import streamlit as st

        secret_val = st.secrets.get(key, "")
        if secret_val:
            os.environ[key] = str(secret_val)
            return str(secret_val).strip()
    except Exception:
        pass

    return default


def get_gemini_api_key() -> str:
    """Return the Gemini API key from environment or Streamlit secrets."""
    key = get_config_value("GEMINI_API_KEY", "") or get_config_value("GOOGLE_API_KEY", "")
    if key and not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = key
    return key


GEMINI_API_KEY = get_gemini_api_key()
# gemini-3.5-flash-lite is the active Gemini Flash model (gemini-2.5-flash is retired for new keys).
GEMINI_MODEL = get_config_value("GEMINI_MODEL", "gemini-3.5-flash-lite")
# gemini-embedding-001 is the active Gemini API v1beta embedding model (text-embedding-004 is retired).
EMBEDDING_MODEL = get_config_value("EMBEDDING_MODEL", "models/gemini-embedding-001")

DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
CHROMA_COLLECTION_NAME = "retail_it_policies"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
TOP_K = 4

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
