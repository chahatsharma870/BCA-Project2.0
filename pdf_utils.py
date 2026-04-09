"""
modules/pdf_utils.py
--------------------
PDF text extraction and retrieval helpers for NexusAI.

Uses PyPDF2 for extraction and a simple keyword-overlap heuristic
to find the most relevant chunk for a given question.
"""

from __future__ import annotations

import re
from typing import BinaryIO

from config import AppConfig


class PDFProcessor:
    """Static methods for PDF ingestion and chunk retrieval."""

    # ── Extraction ────────────────────────────────────────────────

    @staticmethod
    def extract_text(file: BinaryIO) -> str:
        """
        Extract all readable text from a PDF file object.

        Args:
            file: A file-like object (e.g. from st.file_uploader).

        Returns:
            Concatenated page text as a single string.
        """
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except ModuleNotFoundError:
            return ""

        try:
            reader = PdfReader(file)
            pages = (
                page.extract_text() or ""
                for page in reader.pages
            )
            # Collapse excess whitespace between pages
            return re.sub(r"\s{3,}", "\n\n", " ".join(pages))
        except Exception:
            return ""

    # ── Chunking ──────────────────────────────────────────────────

    @staticmethod
    def chunk(text: str, size: int = AppConfig.PDF_CHUNK_SIZE) -> list[str]:
        """
        Split `text` into overlapping chunks of approximately `size` characters.

        An overlap of 10% is used so context is not lost at chunk boundaries.

        Args:
            text: The full document text.
            size: Target chunk size in characters.

        Returns:
            List of text chunks.
        """
        if not text:
            return []

        overlap = max(50, size // 10)
        chunks: list[str] = []
        start = 0

        while start < len(text):
            end = start + size
            chunk = text[start:end]

            # Try to break at a sentence boundary to avoid mid-sentence cuts
            if end < len(text):
                last_period = chunk.rfind(". ")
                if last_period > size // 2:
                    chunk = chunk[: last_period + 1]

            chunks.append(chunk.strip())
            start += len(chunk) - overlap

        return [c for c in chunks if c]

    # ── Retrieval ─────────────────────────────────────────────────

    @staticmethod
    def best_chunk(chunks: list[str], question: str) -> str:
        """
        Return the chunk most likely to contain the answer to `question`.

        Uses a simple TF-style word-overlap score. For production use
        consider replacing with a sentence-transformers embedding search.

        Args:
            chunks:   List of document chunks.
            question: The user's question string.

        Returns:
            The highest-scoring chunk, or the first chunk as fallback.
        """
        if not chunks:
            return ""

        # Tokenise question; remove common stop words
        stop_words = {
            "a", "an", "the", "is", "are", "was", "were", "what",
            "where", "when", "how", "who", "which", "does", "do",
            "in", "of", "to", "for", "on", "at", "by", "with",
        }
        keywords = {
            w
            for w in re.sub(r"[^a-z0-9 ]", "", question.lower()).split()
            if w not in stop_words and len(w) > 2
        }

        if not keywords:
            return chunks[0]

        def score(chunk: str) -> int:
            lower = chunk.lower()
            return sum(kw in lower for kw in keywords)

        return max(chunks, key=score)

    # ── Metadata ──────────────────────────────────────────────────

    @staticmethod
    def word_count(text: str) -> int:
        """Return approximate word count of extracted text."""
        return len(text.split())
