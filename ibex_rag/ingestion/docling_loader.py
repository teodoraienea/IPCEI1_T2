from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from ibex_rag.ingestion.base import BaseDocumentLoader
from ibex_rag.schemas import Document
from ibex_rag.utils import normalize_path, stable_hash

logger = logging.getLogger(__name__)

try:
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
except ImportError:  # pragma: no cover
    DocumentConverter = None
    PdfFormatOption = None
    InputFormat = None
    PdfPipelineOptions = None


DOCLING_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".html",
    ".xhtml",
    ".csv",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}


class DoclingLoader(BaseDocumentLoader):
    source_type = "docling"

    def __init__(self, exports_dir: Optional[Path] = None, save_exports: bool = True) -> None:
        self.exports_dir = exports_dir
        self.save_exports = save_exports

        if DocumentConverter is None:
            self.converter = None
            return

        # Phase 1: disable OCR for stability on digital PDFs
        pdf_options = PdfPipelineOptions()
        pdf_options.do_ocr = False

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)
            }
        )

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in DOCLING_EXTENSIONS

    def load(self, path: Path) -> Document:
        norm = normalize_path(str(path))

        if self.converter is None:
            raise RuntimeError(
                "Docling is not installed. Install it with: pip install docling"
            )

        result = self.converter.convert(path)
        doc = result.document

        text = doc.export_to_markdown()

        metadata = {
            "parser": "docling",
            "source_extension": path.suffix.lower(),
        }

        if self.save_exports and self.exports_dir is not None:
            self.exports_dir.mkdir(parents=True, exist_ok=True)
            stem = stable_hash(norm)

            md_path = self.exports_dir / f"{stem}.md"
            md_path.write_text(text, encoding="utf-8")
            metadata["docling_markdown_path"] = normalize_path(str(md_path))

            try:
                if hasattr(doc, "export_to_dict"):
                    json_path = self.exports_dir / f"{stem}.json"
                    json_path.write_text(json.dumps(doc.export_to_dict(), indent=2), encoding="utf-8")
                    metadata["docling_json_path"] = normalize_path(str(json_path))
            except Exception as exc:
                logger.warning("Could not save Docling JSON export for %s: %s", path, exc)

        return Document(
            doc_id=stable_hash(norm),
            source=norm,
            source_type=self.source_type,
            file_name=path.name,
            text=text,
            title=path.stem,
            metadata=metadata,
        )