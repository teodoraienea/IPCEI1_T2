from __future__ import annotations 
from pathlib import Path
import re

from ibex_rag.ingestion.base import BaseDocumentLoader
from ibex_rag.schemas import Document
from ibex_rag.utils import normalize_path, stable_hash


def rst_to_markdown_headings(text: str) -> str:
    lines = text.splitlines()
    out = []
    i = 0

    adorn_map = {
        "=": "#",
        "-": "##",
        "~": "###",
        "^": "####",
        '"': "#####",
    }

    while i < len(lines):
        if i + 1 < len(lines):
            title = lines[i].rstrip()
            underline = lines[i + 1].strip()

            if title and underline and len(underline) >= len(title.strip()) and len(set(underline)) == 1:
                ch = underline[0]
                if ch in adorn_map:
                    out.append(f"{adorn_map[ch]} {title.strip()}")
                    i += 2
                    continue

        out.append(lines[i])
        i += 1

    return "\n".join(out)


class MarkdownLoader(BaseDocumentLoader):
    source_type = "markdown"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".md", ".markdown", ".rst"}

    def load(self, path: Path) -> Document:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if path.suffix.lower() == ".rst":
            text = rst_to_markdown_headings(text)

        norm = normalize_path(str(path))
        return Document(
            doc_id=stable_hash(norm),
            source=norm,
            source_type=self.source_type,
            file_name=path.name,
            text=text,
            title=path.stem,
        )