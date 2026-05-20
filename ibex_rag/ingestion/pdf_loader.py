from __future__ import annotations

import logging
from pathlib import Path

from ibex_rag.ingestion.base import BaseDocumentLoader
from ibex_rag.schemas import Document
from ibex_rag.utils import normalize_path, stable_hash

logger = logging.getLogger(__name__)

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None


class PDFLoader(BaseDocumentLoader):
    """Initial PDF loader with clean integration points for future structured parsing."""

    source_type = "pdf"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def load(self, path: Path) -> Document:
        norm = normalize_path(str(path))
        if PdfReader is None:
            logger.warning("pypdf not installed; returning PDF placeholder document for %s", norm)
            text = "[PDF extraction unavailable: install pypdf or integrate OCR/table extraction pipeline.]"
        else:
            reader = PdfReader(str(path))
            page_texts = []
            for page_idx, page in enumerate(reader.pages):
                extracted = page.extract_text() or ""
                page_texts.append(f"[Page {page_idx + 1}]\n{extracted}")
            text = "\n\n".join(page_texts)
        return Document(
            doc_id=stable_hash(norm),
            source=norm,
            source_type=self.source_type,
            file_name=path.name,
            text=text,
            title=path.stem,
            metadata={
                "todo": [
                    "Integrate table extraction for register maps.",
                    "Add figure/diagram extraction for multimodal expansion.",
                ]
            },
        )
