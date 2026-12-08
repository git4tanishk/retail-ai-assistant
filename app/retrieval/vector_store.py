from typing import Any

import chromadb
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    TOP_K,
    get_gemini_api_key,
)
from app.ingestion.chunker import split_documents
from app.ingestion.loader import load_pdfs

CHROMA_DIR.mkdir(parents=True, exist_ok=True)
_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = _client.get_or_create_collection(
    name=CHROMA_COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)

_embeddings_client: GoogleGenerativeAIEmbeddings | None = None


def _get_embeddings_client() -> GoogleGenerativeAIEmbeddings:
    """Lazily initialize the Gemini embeddings client."""
    global _embeddings_client
    api_key = get_gemini_api_key()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set it in .env, environment variables, or Streamlit secrets."
        )
    if _embeddings_client is None:
        _embeddings_client = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=api_key,
        )
    return _embeddings_client


def store_chunks(chunks: list[dict[str, Any]]) -> int:
    """Embed and upsert document chunks into ChromaDB."""
    if not chunks:
        return 0

    embeddings_client = _get_embeddings_client()
    texts = [chunk["text"] for chunk in chunks]
    vectors = embeddings_client.embed_documents(texts)

    ids: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        source = str(chunk["source"])
        page = int(chunk["page"])
        chunk_idx = int(chunk.get("chunk_index", idx))
        ids.append(f"{source}::p{page}::c{chunk_idx}")
        metadatas.append({"source": source, "page": page, "chunk_index": chunk_idx})

    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=vectors,
    )
    return len(chunks)


def ensure_vector_store() -> int:
    """Auto-ingest PDFs from data/documents/ if the Chroma collection is empty."""
    if collection.count() > 0:
        return collection.count()

    documents = load_pdfs()
    if not documents:
        return 0

    chunks = split_documents(documents)
    store_chunks(chunks)
    return collection.count()


def search_chunks(query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    """Retrieve the top-k most relevant chunks from ChromaDB for a query."""
    total_records = ensure_vector_store()
    if total_records == 0:
        return []

    embeddings_client = _get_embeddings_client()
    query_vector = embeddings_client.embed_query(query)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, total_records),
        include=["documents", "metadatas", "distances"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    formatted: list[dict[str, Any]] = []
    for text, meta, distance in zip(documents, metadatas, distances):
        formatted.append(
            {
                "text": text,
                "source": meta.get("source", "unknown"),
                "page": int(meta.get("page", 0)),
                "distance": float(distance),
            }
        )
    return formatted
