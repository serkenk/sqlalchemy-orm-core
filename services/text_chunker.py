import schemas


class TextChunkerService:
    """Splits parsed document pages into overlapping semantic chunks."""

    DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size).")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        """Recursively splits raw text into chunks respecting structural boundaries."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        units = self._split_into_atomic_units(cleaned, self.DEFAULT_SEPARATORS)
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for unit in units:
            unit_len = len(unit)
            if current_parts and current_len + unit_len > self.chunk_size:
                chunk_str = "".join(current_parts).strip()
                if chunk_str:
                    chunks.append(chunk_str)
                current_parts, current_len = self._build_overlap_buffer(current_parts)
                if current_len + unit_len > self.chunk_size:
                    current_parts, current_len = [], 0

            current_parts.append(unit)
            current_len += unit_len

        if current_parts:
            tail = "".join(current_parts).strip()
            if tail:
                chunks.append(tail)

        return chunks

    def _split_into_atomic_units(
        self, text: str, separators: tuple[str, ...]
    ) -> list[str]:
        """Breaks text down using the first applicable separator recursively."""
        if len(text) <= self.chunk_size or not separators:
            return [text]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        raw_parts = text.split(sep)
        if len(raw_parts) == 1:
            return self._split_into_atomic_units(text, remaining_seps)

        units: list[str] = []
        for idx, part in enumerate(raw_parts):
            piece = part + sep if idx < len(raw_parts) - 1 else part
            if not piece:
                continue
            if len(piece) > self.chunk_size:
                units.extend(self._split_into_atomic_units(piece, remaining_seps))
            else:
                units.append(piece)
        return units

    def _build_overlap_buffer(self, parts: list[str]) -> tuple[list[str], int]:
        """Retains trailing segments up to chunk_overlap characters for continuity."""
        if self.chunk_overlap == 0:
            return [], 0

        overlap_parts: list[str] = []
        total = 0
        for part in reversed(parts):
            if total + len(part) > self.chunk_overlap:
                if not overlap_parts:
                    tail_slice = part[-self.chunk_overlap :]
                    overlap_parts.insert(0, tail_slice)
                    total += len(tail_slice)
                break
            overlap_parts.insert(0, part)
            total += len(part)
        return overlap_parts, total

    def chunk_pages(
        self, pages: list[schemas.ParsedDocumentPage]
    ) -> list[schemas.DocumentChunk]:
        """Converts parsed document pages into indexed DocumentChunk items."""
        chunks: list[schemas.DocumentChunk] = []
        chunk_idx = 0

        for page in pages:
            page_chunks = self.split_text(page.content)
            for content in page_chunks:
                chunks.append(
                    schemas.DocumentChunk(
                        source=page.source,
                        page_number=page.page_number,
                        chunk_index=chunk_idx,
                        content=content,
                    )
                )
                chunk_idx += 1

        return chunks
