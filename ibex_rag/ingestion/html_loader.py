from __future__ import annotations

import re
from pathlib import Path

from ibex_rag.ingestion.base import BaseDocumentLoader
from ibex_rag.schemas import Document
from ibex_rag.utils import compact_whitespace, normalize_path, stable_hash

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    BeautifulSoup = None


class HTMLLoader(BaseDocumentLoader):
    source_type = "html"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".html", ".htm"}

    def load(self, path: Path) -> Document:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        title = path.stem
        if BeautifulSoup is not None:
            soup = BeautifulSoup(raw, "html.parser")
            if soup.title and soup.title.text.strip():
                title = soup.title.text.strip()
            text = compact_whitespace("\n".join(soup.stripped_strings))
        else:
            text = compact_whitespace(re.sub(r"<[^>]+>", " ", raw))
        norm = normalize_path(str(path))
        return Document(
            doc_id=stable_hash(norm),
            source=norm,
            source_type=self.source_type,
            file_name=path.name,
            text=text,
            title=title,
        )
