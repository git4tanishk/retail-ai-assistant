from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.config import DOCUMENTS_DIR


def load_pdfs(documents_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load all PDF files in documents_dir page by page with source and page metadata."""
    target_dir = documents_dir or DOCUMENTS_DIR
    if not target_dir.exists():
        return []

    pages: list[dict[str, Any]] = []
    for pdf_path in sorted(target_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            pages.append(
                {
                    "source": pdf_path.name,
                    "page": page_number,
                    "text": text,
                }
            )
    return pages
