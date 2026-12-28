
"""PDF extraction module for CampusSage AI.

Extracts text page by page while preserving original PDF page numbers.
"""

from pathlib import Path
import json
from datetime import datetime, timezone
from typing import Any

import pymupdf


def extract_pdf(pdf_path: str | Path) -> dict[str, Any]:
    """Extract text and metadata from a PDF document.

    Page numbers in the result are 1-based, matching the PDF viewer.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    pages = []

    try:
        with pymupdf.open(path) as document:
            if document.is_encrypted:
                raise ValueError(
                    "The PDF is encrypted and requires a password."
                )

            total_pages = len(document)

            if total_pages == 0:
                raise ValueError("The PDF contains no pages.")

            for page_index, page in enumerate(document):
                text = page.get_text("text", sort=True).strip()

                pages.append({
                    "page_number": page_index + 1,
                    "text": text,
                    "character_count": len(text),
                    "has_text": bool(text),
                })

            metadata = document.metadata or {}

    except pymupdf.FileDataError as exc:
        raise ValueError(
            f"The PDF is invalid or cannot be read: {exc}"
        ) from exc

    pages_with_text = sum(page["has_text"] for page in pages)
    empty_pages = total_pages - pages_with_text
    total_characters = sum(
        page["character_count"] for page in pages
    )

    if pages_with_text == 0:
        status = "no_extractable_text"
    elif empty_pages > 0:
        status = "completed_with_empty_pages"
    else:
        status = "completed"

    return {
        "document": {
            "filename": path.name,
            "source_path": str(path.resolve()),
            "title": metadata.get("title") or path.stem,
            "author": metadata.get("author") or "",
            "total_pages": total_pages,
        },
        "extraction": {
            "status": status,
            "pages_with_text": pages_with_text,
            "empty_pages": empty_pages,
            "total_characters": total_characters,
            "extracted_at": datetime.now(
                timezone.utc
            ).isoformat(),
        },
        "pages": pages,
    }


def save_extraction(
    result: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Save extracted PDF content as UTF-8 JSON."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return destination
