"""Safe PDF resume text extraction with size, page-count, and cleanup guards."""

import logging
from typing import BinaryIO

import fitz

logger = logging.getLogger(__name__)

# 5 MB is ample for text-based resume PDFs while blocking oversized uploads.
MAX_PDF_BYTES = 5 * 1024 * 1024
# 15 pages accommodates extended CVs while limiting parser work per upload.
MAX_PDF_PAGES = 15


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails safety, format, or size validation."""


def extract_text_from_pdf(
    pdf_file: BinaryIO,
    *,
    max_bytes: int = MAX_PDF_BYTES,
    max_pages: int = MAX_PDF_PAGES,
) -> str:
    """Safely extract text content from an uploaded PDF file.

    Enforces maximum file size and page count, rejects empty/corrupted/encrypted
    or non-PDF payloads, and guarantees PyMuPDF document cleanup.
    """
    raw_bytes = pdf_file.read(max_bytes + 1)
    if not raw_bytes:
        raise PDFValidationError("The uploaded PDF file is empty.")
    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise PDFValidationError(
            f"PDF file exceeds the maximum allowed size of {max_mb:g} MB."
        )
    if b"%PDF-" not in raw_bytes[:1024]:
        raise PDFValidationError(
            "The uploaded file is not a valid PDF document."
        )

    try:
        with fitz.open(stream=raw_bytes, filetype="pdf") as pdf_document:
            if pdf_document.is_encrypted:
                raise PDFValidationError(
                    "Encrypted PDF files are not supported. Please upload an unlocked resume PDF."
                )
            page_count = len(pdf_document)
            if page_count == 0:
                raise PDFValidationError("The uploaded PDF contains no pages.")
            if page_count > max_pages:
                raise PDFValidationError(
                    f"PDF file exceeds the maximum allowed page count of {max_pages} pages."
                )
            return "".join(page.get_text() for page in pdf_document)
    except PDFValidationError:
        raise
    except (fitz.FileDataError, RuntimeError, ValueError) as exc:
        logger.exception("Failed to parse uploaded PDF document: %s", type(exc).__name__)
        raise PDFValidationError(
            "The uploaded file could not be read as a valid PDF."
        ) from exc
