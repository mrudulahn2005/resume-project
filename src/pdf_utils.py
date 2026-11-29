"""PDF-to-text conversion helper for CampusPe Candidate-JD Fit.

Extracts text from uploaded PDF bytes using `pypdf` and normalizes formatting
with `clean_text` from `src/data_prep.py`.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

from pypdf import PdfReader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_prep import clean_text  # noqa: E402


def extract_text_from_pdf(pdf_bytes: bytes) -> Tuple[str, Dict[str, Any]]:
    """Extract and clean text from raw PDF bytes.

    Returns `(cleaned_text, metadata)` where `metadata` includes page, word, and char counts.
    Raises `ValueError` if the PDF is encrypted or has no extractable text layer.
    """
    if not pdf_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("PDF is password-protected and cannot be read.") from exc

    page_texts = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            page_texts.append(txt)

    raw_text = "\n\n".join(page_texts)
    cleaned = clean_text(raw_text)
    if not cleaned:
        raise ValueError("No selectable text found in PDF (scanned/image-only PDFs are not supported without OCR).")

    meta = {
        "pages": len(reader.pages),
        "words": len(cleaned.split()),
        "chars": len(cleaned),
    }
    return cleaned, meta
