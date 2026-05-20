from __future__ import annotations

from typing import List

from ibex_rag.schemas import Chunk, FigureArtifact
from ibex_rag.utils import estimate_tokens, stable_hash


def figure_to_chunk(fig: FigureArtifact) -> Chunk | None:
    text = (fig.summary_text or "").strip()

    if not text:
        return None

    chunk_id = stable_hash(f"figure_chunk::{fig.figure_id}::{text[:120]}")

    section_path = fig.section_path or ["Figure"]
    section_title = section_path[-1] if section_path else "Figure"

    return Chunk(
        chunk_id=chunk_id,
        doc_id=fig.doc_id,
        source=fig.source,
        source_type="figure",
        file_name=fig.file_name,
        doc_type="figure",
        content_type="figure_text",
        component_scope=list(fig.component_scope or ["unknown"]),
        section_title=section_title,
        section_path=list(section_path),
        heading_level=0,
        text=text,
        display_text=(
            f"[Generated figure representation]\n"
            f"Figure ID: {fig.figure_id}\n"
            f"Source document: {fig.source_document_path or fig.source}\n"
            f"Source image: {fig.image_path or 'not available'}\n"
            f"Diagram type: {fig.diagram_type or 'unknown'}\n"
            f"Caption: {fig.caption or 'not available'}\n\n"
            f"{text}"
        ),
        structured_payload={
            "figure_id": fig.figure_id,
            "diagram_type": fig.diagram_type,
            "caption": fig.caption,
            "image_path": fig.image_path,
            "source_document_path": fig.source_document_path,
            "page_number": fig.page_number,
            "origin_kind": fig.metadata.get("origin_kind"),
            "visible_labels": fig.visible_labels,
            "linked_chunk_ids": fig.linked_chunk_ids,
        },
        entity_mentions=[],
        source_scope=list(fig.source_scope or []),
        has_table=False,
        authority_level=1,
        version=None,
        parent_chunk_id=None,
        sibling_chunk_ids=[],
        token_count=estimate_tokens(text),
        metadata={
            "modality": "figure",
            "figure_id": fig.figure_id,
            "diagram_type": fig.diagram_type or "unknown",
            "caption": fig.caption,
            "image_path": fig.image_path,
            "source_document_path": fig.source_document_path,
            "visible_labels": fig.visible_labels,
            "page_number": fig.page_number,
            "generated_from": "FigureArtifact.summary_text",
            "evidence_strength": "secondary",
        }
    )


def build_figure_chunks(figures: List[FigureArtifact]) -> List[Chunk]:
    chunks: List[Chunk] = []

    for fig in figures:
        chunk = figure_to_chunk(fig)
        if chunk is not None:
            chunks.append(chunk)

    return chunks