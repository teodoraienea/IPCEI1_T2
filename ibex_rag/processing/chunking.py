from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from ibex_rag.processing.metadata import infer_content_type
from ibex_rag.schemas import Chunk, Document
from ibex_rag.utils import estimate_tokens, stable_hash


@dataclass(slots=True)
class Section:
    title: str
    path: List[str]
    level: int
    text: str


def extract_headings(text: str) -> List[Tuple[int, str, int]]:
    headings: List[Tuple[int, str, int]] = []
    for idx, line in enumerate(text.splitlines()):
        match = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if match:
            headings.append((len(match.group(1)), match.group(2).strip(), idx))
    return headings


def split_into_sections(text: str) -> List[Section]:
    lines = text.splitlines()
    headings = extract_headings(text)
    if not headings:
        return [Section(title="Document", path=["Document"], level=0, text=text.strip())]

    sections: List[Section] = []
    stack: List[Tuple[int, str]] = []
    for idx, (level, title, line_no) in enumerate(headings):
        end = headings[idx + 1][2] if idx + 1 < len(headings) else len(lines)
        body = "\n".join(lines[line_no:end]).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        sections.append(Section(title=title, path=[item[1] for item in stack], level=level, text=body))
    return sections


def split_long_text(text: str, max_chars: int = 1200, overlap: int = 180) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
    out: List[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
            continue
        if current:
            out.append(current)
        if len(paragraph) > max_chars:
            start = 0
            while start < len(paragraph):
                out.append(paragraph[start : start + max_chars].strip())
                start += max(1, max_chars - overlap)
            current = ""
        else:
            current = paragraph
    if current:
        out.append(current)

    if overlap > 0 and len(out) > 1:
        merged: List[str] = []
        for idx, chunk in enumerate(out):
            if idx == 0:
                merged.append(chunk)
            else:
                merged.append((out[idx - 1][-overlap:] + "\n\n" + chunk).strip())
        return merged
    return out


def build_chunks(document: Document) -> List[Chunk]:
    sections = split_into_sections(document.text)
    doc_type = document.metadata.get("doc_type", "general")
    component_scope = document.metadata.get("component_scope", ["unknown"])
    authority_level = int(document.metadata.get("authority_level", 1))

    chunks: List[Chunk] = []
    previous_chunk_id: str | None = None

    for section_idx, section in enumerate(sections):
        pieces = split_long_text(section.text)
        sibling_ids: List[str] = []
        built_for_section: List[Chunk] = []
        for piece_idx, piece in enumerate(pieces):
            chunk_id = stable_hash(f"{document.source}::{section_idx}::{piece_idx}::{piece[:120]}")
            content_type = infer_content_type(piece)
            chunk = Chunk(
                chunk_id=chunk_id,
                doc_id=document.doc_id,
                source=document.source,
                source_type=document.source_type,
                file_name=document.file_name,
                doc_type=doc_type,
                content_type=content_type,
                component_scope=list(component_scope),
                section_title=section.title,
                section_path=list(section.path),
                heading_level=section.level,
                text=piece,
                display_text=piece,
                entity_mentions=[],
                source_scope=list(document.source_scope),
                has_table=content_type in {"table", "register_table"},
                authority_level=authority_level,
                version=document.version or document.metadata.get("version"),
                parent_chunk_id=previous_chunk_id,
                token_count=estimate_tokens(piece),
                metadata={"section_index": section_idx, "piece_index": piece_idx},
            )
            sibling_ids.append(chunk_id)
            previous_chunk_id = chunk_id
            built_for_section.append(chunk)
        for chunk in built_for_section:
            chunk.sibling_chunk_ids = [cid for cid in sibling_ids if cid != chunk.chunk_id]
            chunks.append(chunk)
    return chunks


def build_corpus_chunks(documents: Sequence[Document]) -> List[Chunk]:
    out: List[Chunk] = []
    for document in documents:
        out.extend(build_chunks(document))
    return out
