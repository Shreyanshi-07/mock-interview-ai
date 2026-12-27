"""Tests for resume service."""

from io import BytesIO

from reportlab.pdfgen import canvas

from app.services.resume_service import extract_text_from_pdf


def create_test_pdf(text: str) -> BytesIO:
    """Create a simple PDF for testing."""

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer)

    pdf.drawString(100, 750, text)

    pdf.save()

    buffer.seek(0)

    return buffer


def test_extract_text_from_valid_pdf():
    """Test extraction from valid PDF."""

    test_text = "Software Engineer with Python skills"

    pdf_buffer = create_test_pdf(test_text)

    result = extract_text_from_pdf(pdf_buffer)

    assert isinstance(result, str)

    assert len(result) > 0


def test_extract_text_handles_empty_pdf():
    """Test extraction from empty PDF."""

    pdf_buffer = create_test_pdf("")

    result = extract_text_from_pdf(pdf_buffer)

    assert isinstance(result, str)

def test_extract_text_returns_string():
    """Ensure function always returns string."""

    pdf_buffer = create_test_pdf("Hello")

    result = extract_text_from_pdf(pdf_buffer)

    assert type(result) is str


def test_extract_text_rejects_empty_bytes_and_non_pdf():
    """Zero-byte streams and non-PDF payloads raise safe PDFValidationError."""
    import pytest

    from app.services.resume_service import PDFValidationError

    with pytest.raises(PDFValidationError, match="empty"):
        extract_text_from_pdf(BytesIO(b""))

    with pytest.raises(PDFValidationError, match="not a valid PDF"):
        extract_text_from_pdf(BytesIO(b"plain text disguised as resume.pdf"))


def test_extract_text_enforces_max_size_without_reading_full_stream():
    """Oversized uploads fail fast using bounded read(max_bytes + 1)."""
    import pytest

    from app.services.resume_service import PDFValidationError

    requested_sizes = []

    class _TrackingStream:
        def read(self, size=-1):
            requested_sizes.append(size)
            return b"%PDF-1.4\n" + b"x" * size

    with pytest.raises(PDFValidationError, match="maximum allowed size"):
        extract_text_from_pdf(_TrackingStream(), max_bytes=1024)

    assert requested_sizes == [1025]


def test_extract_text_enforces_max_pages():
    """PDFs exceeding max_pages raise PDFValidationError."""
    import pytest

    from app.services.resume_service import PDFValidationError

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for idx in range(4):
        pdf.drawString(100, 750, f"Page {idx + 1}")
        pdf.showPage()
    pdf.save()
    buffer.seek(0)

    with pytest.raises(PDFValidationError, match="maximum allowed page count of 3"):
        extract_text_from_pdf(buffer, max_pages=3)


def test_extract_text_rejects_corrupted_pdf_and_closes_document():
    """Corrupted PDF data raises PDFValidationError and valid calls close PyMuPDF handle."""
    from unittest.mock import MagicMock, patch

    import pytest

    from app.services.resume_service import PDFValidationError

    with pytest.raises(PDFValidationError, match="could not be read"):
        extract_text_from_pdf(BytesIO(b"%PDF-1.4\n%%corrupted-garbage-bytes"))

    valid_bytes = create_test_pdf("Valid resume content").getvalue()
    mock_page = MagicMock()
    mock_page.get_text.return_value = "Valid resume content"
    mock_doc = MagicMock()
    mock_doc.is_encrypted = False
    mock_doc.__len__.return_value = 1
    mock_doc.__iter__.return_value = iter([mock_page])
    mock_doc.__enter__.return_value = mock_doc

    with patch("app.services.resume_service.fitz.open", return_value=mock_doc):
        assert extract_text_from_pdf(BytesIO(valid_bytes)) == "Valid resume content"

    assert mock_doc.__exit__.called


def test_extract_text_rejects_encrypted_pdf():
    """Encrypted PDFs are rejected cleanly with PDFValidationError."""
    from unittest.mock import MagicMock, patch

    import pytest

    from app.services.resume_service import PDFValidationError

    valid_bytes = create_test_pdf("Secret").getvalue()
    mock_doc = MagicMock()
    mock_doc.is_encrypted = True
    mock_doc.__enter__.return_value = mock_doc

    with (
        patch("app.services.resume_service.fitz.open", return_value=mock_doc),
        pytest.raises(PDFValidationError, match="Encrypted"),
    ):
        extract_text_from_pdf(BytesIO(valid_bytes))

    assert mock_doc.__exit__.called


def test_extract_text_constants_documented_for_shared_callers():
    """Shared resume size/page constants remain positive and usable by Resume Analyzer / Job Match."""
    from app.services.resume_service import MAX_PDF_BYTES, MAX_PDF_PAGES

    assert MAX_PDF_BYTES == 5 * 1024 * 1024
    assert MAX_PDF_PAGES == 15
