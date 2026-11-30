from unittest.mock import MagicMock, patch

import pytest

from services.document_parser import DocumentParserService


def test_clean_text_normalizes_whitespace() -> None:
    """Verifies clean_text collapses extra spaces, newlines, and non-breaking spaces."""
    raw = "Hello\xa0\xa0   world!\t\t\n\n\n\nSecond paragraph.   "
    cleaned = DocumentParserService.clean_text(raw)
    assert cleaned == "Hello world!\n\nSecond paragraph."


def test_parse_bytes_txt_and_markdown() -> None:
    """Verifies .txt and .md byte streams return single-page cleaned content."""
    parser = DocumentParserService()

    txt_bytes = b"Line one.\n\n\nLine two.   "
    txt_pages = parser.parse_bytes(file_bytes=txt_bytes, filename="notes.txt")
    assert len(txt_pages) == 1
    assert txt_pages[0].source == "notes.txt"
    assert txt_pages[0].page_number == 1
    assert txt_pages[0].content == "Line one.\n\nLine two."

    md_bytes = b"# Heading\n\nParagraph   text."
    md_pages = parser.parse_bytes(file_bytes=md_bytes, filename="README.MD")
    assert len(md_pages) == 1
    assert md_pages[0].source == "README.MD"
    assert md_pages[0].page_number == 1
    assert md_pages[0].content == "# Heading\n\nParagraph text."


def test_parse_bytes_empty_text_returns_empty_list() -> None:
    """Verifies whitespace-only text files yield an empty page list."""
    parser = DocumentParserService()
    pages = parser.parse_bytes(file_bytes=b"   \n\t  ", filename="empty.txt")
    assert pages == []


def test_parse_bytes_unsupported_extension_raises() -> None:
    """Verifies unsupported file extensions raise ValueError."""
    parser = DocumentParserService()
    with pytest.raises(ValueError, match="Unsupported file format"):
        parser.parse_bytes(file_bytes=b"col1,col2", filename="data.csv")


@patch("services.document_parser.PdfReader")
def test_parse_bytes_pdf_skips_empty_pages(mock_pdf_reader: MagicMock) -> None:
    """Verifies PDF parsing preserves 1-based page numbers and skips blank pages."""
    page_1 = MagicMock()
    page_1.extract_text.return_value = "First page\xa0  content."

    page_2 = MagicMock()
    page_2.extract_text.return_value = "   \n\t  "

    page_3 = MagicMock()
    page_3.extract_text.return_value = "Third page\n\n\ncontent."

    mock_reader_instance = MagicMock()
    mock_reader_instance.pages = [page_1, page_2, page_3]
    mock_pdf_reader.return_value = mock_reader_instance

    parser = DocumentParserService()
    pages = parser.parse_bytes(file_bytes=b"%PDF-1.4 fake bytes", filename="guide.pdf")

    assert len(pages) == 2
    assert pages[0].source == "guide.pdf"
    assert pages[0].page_number == 1
    assert pages[0].content == "First page content."

    assert pages[1].source == "guide.pdf"
    assert pages[1].page_number == 3
    assert pages[1].content == "Third page\n\ncontent."
