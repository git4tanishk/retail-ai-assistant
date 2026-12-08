from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split page-level documents into overlapping chunks while preserving source and page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    for doc in documents:
        source = str(doc["source"])
        page = int(doc["page"])
        text = str(doc.get("text", "")).strip()
        if not text:
            continue

        parts = splitter.split_text(text)
        for chunk_index, part in enumerate(parts):
            cleaned = part.strip()
            if not cleaned:
                continue
            chunks.append(
                {
                    "text": cleaned,
                    "source": source,
                    "page": page,
                    "chunk_index": chunk_index,
                }
            )
    return chunks
