import io
import re
from pathlib import Path

from pypdf import PdfReader

import schemas


class DocumentParserService:
    """Extracts and normalizes text content from TXT, Markdown, and PDF files."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

    @staticmethod
    def clean_text(raw_text: str) -> str:
        """Normalizes whitespace, line breaks, and non-breaking spaces."""
        text = raw_text.replace("\xa0", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def parse_bytes(
        self, file_bytes: bytes, filename: str
    ) -> list[schemas.ParsedDocumentPage]:
        """Parses raw file bytes into structured, page-indexed document pages."""
        extension = Path(filename).suffix.lower()
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {extension}")

        if extension in {".txt", ".md"}:
            decoded = file_bytes.decode("utf-8")
            cleaned = self.clean_text(decoded)
            if not cleaned:
                return []
            return [
                schemas.ParsedDocumentPage(
                    source=filename,
                    page_number=1,
                    content=cleaned,
                )
            ]

        return self._parse_pdf(file_bytes=file_bytes, filename=filename)

    def _parse_pdf(
        self, file_bytes: bytes, filename: str
    ) -> list[schemas.ParsedDocumentPage]:
        """Extracts text page-by-page from a PDF byte stream."""
        reader = PdfReader(io.BytesIO(file_bytes))
        pages: list[schemas.ParsedDocumentPage] = []

        for index, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = self.clean_text(raw_text)
            if cleaned:
                pages.append(
                    schemas.ParsedDocumentPage(
                        source=filename,
                        page_number=index,
                        content=cleaned,
                    )
                )

        return pages
