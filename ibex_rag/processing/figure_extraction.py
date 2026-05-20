from __future__ import annotations

import re
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from pathlib import Path
from typing import Tuple

from ibex_rag.schemas import Document, FigureArtifact
from ibex_rag.utils import normalize_path, stable_hash

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".svg"
}

RST_FIGURE_RE = re.compile(
    r"(?P<block>^\s*\.\.\s+(?:figure|image)::\s+(?P<path>\S+)(?:\n(?:\s{3,}.*|\s*)*)?)",
    re.MULTILINE,
)

MD_IMAGE_RE = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)"
)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read Docling JSON %s: %s", path, exc)
        return None


def _build_ref_index(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    ref_index: Dict[str, Dict[str, Any]] = {}

    for section_name in ["texts", "groups", "tables", "pictures", "key_value_items", "form_items"]:
        for obj in payload.get(section_name, []) or []:
            if isinstance(obj, dict) and "self_ref" in obj:
                ref_index[obj["self_ref"]] = obj

    return ref_index


def _resolve_image_path(source_doc_path: str, ref_path: str) -> Optional[str]:
    ref_path = ref_path.strip().strip("<>").split()[0]
    source_dir = Path(source_doc_path).parent
    candidate = (source_dir / ref_path).resolve()

    # Preserve project-relative path when possible
    if candidate.exists():
        try:
            return normalize_path(str(candidate.relative_to(Path.cwd().resolve())))
        except Exception:
            return normalize_path(str(candidate))

    # fallback non-resolved path
    fallback = source_dir / ref_path
    return normalize_path(str(fallback))


def _section_path_before_line(text: str, char_pos: int) -> List[str]:
    before = text[:char_pos]
    headings = []

    for line in before.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if not m:
            continue

        level = len(m.group(1))
        title = m.group(2).strip()

        while headings and headings[-1][0] >= level:
            headings.pop()

        headings.append((level, title))

    return [title for _, title in headings] or ["Document"]


def _resolve_ref(ref: Any, ref_index: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if isinstance(ref, dict) and "$ref" in ref:
        return ref_index.get(ref["$ref"])
    if isinstance(ref, str):
        return ref_index.get(ref)
    return None


def _collect_text_from_node(node: Optional[Dict[str, Any]], ref_index: Dict[str, Dict[str, Any]], depth: int = 0) -> List[str]:
    if not node or depth > 4:
        return []

    texts: List[str] = []

    text = node.get("text")
    if isinstance(text, str) and text.strip():
        texts.append(text.strip())

    for child_ref in node.get("children", []) or []:
        child = _resolve_ref(child_ref, ref_index)
        if child:
            texts.extend(_collect_text_from_node(child, ref_index, depth + 1))

    return texts


def _extract_caption_from_picture(pic: Dict[str, Any], ref_index: Dict[str, Dict[str, Any]]) -> Optional[str]:
    parts: List[str] = []

    for ref in pic.get("captions", []) or []:
        node = _resolve_ref(ref, ref_index)
        if node:
            parts.extend(_collect_text_from_node(node, ref_index))

    text = "\n".join(x for x in parts if x).strip()
    return text or None


def _extract_page_number(node: Dict[str, Any]) -> Optional[int]:
    prov = node.get("prov") or []
    if isinstance(prov, list):
        for entry in prov:
            if isinstance(entry, dict):
                for key in ["page_no", "page_number", "page"]:
                    value = entry.get(key)
                    if isinstance(value, int):
                        return value
                    if isinstance(value, str) and value.isdigit():
                        return int(value)
    return None


def _clean_nearby_text(text: str) -> str:
    text = text.replace("<!-- image -->", "").strip()
    text = "\n".join(line.rstrip() for line in text.splitlines())
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def _nearby_text_around(text: str, start: int, end: int, window_chars: int = 1200) -> Tuple[str, str, str]:
    before = text[max(0, start - window_chars):start].strip()
    after = text[end:min(len(text), end + window_chars)].strip()
    nearby = (before + "\n\n" + after).strip()
    return _clean_nearby_text(before), _clean_nearby_text(after), _clean_nearby_text(nearby)


def _extract_nearby_text_from_doc(doc: Document) -> str:
    snippet = "\n".join(doc.text.splitlines()[:20]).strip()
    return _clean_nearby_text(snippet)


def _caption_from_rst_block(block: str) -> Optional[str]:
    lines = block.splitlines()
    caption_lines = []
    in_options = True

    for line in lines[1:]:
        stripped = line.strip()

        if not stripped:
            if caption_lines:
                break
            continue

        if stripped.startswith(":"):
            continue

        if line.startswith("   ") or line.startswith("\t"):
            caption_lines.append(stripped)

    caption = " ".join(caption_lines).strip()
    return caption or None


def _extract_rst_md_referenced_figures(doc: Document) -> List[FigureArtifact]:
    figures: List[FigureArtifact] = []

    source_path = doc.source
    text = doc.text

    # RST figures/images
    for idx, match in enumerate(RST_FIGURE_RE.finditer(text)):
        ref_path = match.group("path")
        block = match.group("block")
        start, end = match.span()

        image_path = _resolve_image_path(source_path, ref_path)
        caption = _caption_from_rst_block(block)
        section_path = _section_path_before_line(text, start)
        before, after, nearby = _nearby_text_around(text, start, end)

        fig_id = stable_hash(f"{doc.doc_id}::rst::{idx}::{image_path}")

        figures.append(
            FigureArtifact(
                figure_id=fig_id,
                doc_id=doc.doc_id,
                source=doc.source,
                source_document_path=doc.source,
                file_name=Path(image_path).name if image_path else Path(ref_path).name,
                page_number=None,
                figure_label=caption or Path(ref_path).stem,
                caption=caption,
                nearby_text=nearby,
                nearby_text_before=before,
                nearby_text_after=after,
                extracted_text="",
                summary_text="",
                image_path=image_path,
                section_path=section_path,
                component_scope=_infer_component_scope(doc),
                source_scope=_infer_source_scope(doc),
                diagram_type=None,
                figure_reference_text=block,
                metadata={
                    "origin_kind": "rst_figure_reference",
                    "raw_ref_path": ref_path,
                },
            )
        )

    # Markdown images
    for idx, match in enumerate(MD_IMAGE_RE.finditer(text)):
        ref_path = match.group("path")
        alt = match.group("alt")
        start, end = match.span()

        image_path = _resolve_image_path(source_path, ref_path)
        section_path = _section_path_before_line(text, start)
        before, after, nearby = _nearby_text_around(text, start, end)

        fig_id = stable_hash(f"{doc.doc_id}::md::{idx}::{image_path}")

        figures.append(
            FigureArtifact(
                figure_id=fig_id,
                doc_id=doc.doc_id,
                source=doc.source,
                source_document_path=doc.source,
                file_name=Path(image_path).name if image_path else Path(ref_path).name,
                page_number=None,
                figure_label=alt or Path(ref_path).stem,
                caption=alt or None,
                nearby_text=nearby,
                nearby_text_before=before,
                nearby_text_after=after,
                extracted_text="",
                summary_text="",
                image_path=image_path,
                section_path=section_path,
                component_scope=_infer_component_scope(doc),
                source_scope=_infer_source_scope(doc),
                diagram_type=None,
                figure_reference_text=match.group(0),
                metadata={
                    "origin_kind": "markdown_image_reference",
                    "raw_ref_path": ref_path,
                },
            )
        )

    return figures


def _infer_figure_label(file_name: str, picture_node: Optional[Dict[str, Any]] = None) -> str:
    if picture_node:
        label = picture_node.get("name") or picture_node.get("label")
        if isinstance(label, str) and label.strip() and label.strip().lower() != "picture":
            return label.strip()

    stem = Path(file_name).stem.replace("_", " ").replace("-", " ").strip()
    return stem if stem else "figure"


def _infer_component_scope(doc: Document) -> List[str]:
    if "component_scope" in doc.metadata and isinstance(doc.metadata["component_scope"], list):
        vals = [str(x).strip() for x in doc.metadata["component_scope"] if str(x).strip()]
        if vals:
            return vals

    src = doc.source.lower()
    scopes = []
    for token in ["ibex", "cv32e40p", "opentitan", "axi", "earlgrey", "darjeeling", "ast", "riscv"]:
        if token in src:
            scopes.append(token)
    return scopes or ["unknown"]


def _infer_source_scope(doc: Document) -> List[str]:
    src = normalize_path(doc.source)
    parts = [p for p in Path(src).parts if p not in {".", ""}]
    return [str(p).lower() for p in parts[-6:]]


def _make_source_image_figure(doc: Document) -> FigureArtifact:
    fig_id = stable_hash(f"{doc.doc_id}::source_image")
    return FigureArtifact(
        figure_id=fig_id,
        doc_id=doc.doc_id,
        source=doc.source,
        file_name=doc.file_name,
        page_number=1,
        figure_label=_infer_figure_label(doc.file_name),
        caption=None,
        nearby_text=_extract_nearby_text_from_doc(doc),
        extracted_text="",
        summary_text="",
        image_path=normalize_path(doc.source),
        section_path=[Path(doc.file_name).stem],
        component_scope=_infer_component_scope(doc),
        source_scope=_infer_source_scope(doc),
        diagram_type=None,
        metadata={
            "parser": "docling",
            "origin_kind": "source_image",
            "docling_json_path": doc.metadata.get("docling_json_path"),
        },
    )


def _make_docling_picture_figure(doc: Document, pic: Dict[str, Any], ref_index: Dict[str, Dict[str, Any]], idx: int) -> FigureArtifact:
    page_number = _extract_page_number(pic)
    caption = _extract_caption_from_picture(pic, ref_index)
    nearby_text = _extract_nearby_text_from_doc(doc)
    figure_label = _infer_figure_label(doc.file_name, pic)

    fig_id = stable_hash(f"{doc.doc_id}::{page_number or 'nopage'}::{idx}::{figure_label}")

    return FigureArtifact(
        figure_id=fig_id,
        doc_id=doc.doc_id,
        source=doc.source,
        file_name=doc.file_name,
        page_number=page_number,
        figure_label=figure_label,
        caption=caption,
        nearby_text=nearby_text,
        extracted_text="",
        summary_text="",
        image_path=normalize_path(doc.source) if Path(doc.source).suffix.lower() in IMAGE_EXTENSIONS else None,
        section_path=[Path(doc.file_name).stem],
        component_scope=_infer_component_scope(doc),
        source_scope=_infer_source_scope(doc),
        diagram_type=None,
        metadata={
            "parser": "docling",
            "origin_kind": "docling_picture",
            "docling_json_path": doc.metadata.get("docling_json_path"),
            "raw_node_keys": sorted(list(pic.keys())),
        },
    )


def extract_figures_from_documents(documents: List[Document]) -> List[FigureArtifact]:
    figures: List[FigureArtifact] = []
    seen_image_paths = set()

    for doc in documents:
        src_ext = Path(doc.source).suffix.lower()

        # 1) Extract explicit RST/MD references from text documents
        if src_ext in {".rst", ".md", ".markdown"}:
            for fig in _extract_rst_md_referenced_figures(doc):
                if fig.image_path:
                    seen_image_paths.add(fig.image_path)
                figures.append(fig)

        # 2) Standalone image documents become fallback figures only if not already referenced
        if src_ext in IMAGE_EXTENSIONS:
            norm = normalize_path(doc.source)
            if norm not in seen_image_paths:
                figures.append(_make_source_image_figure(doc))
            continue

        # 3) Non-image docs: extract explicit Docling pictures only
        json_path_raw = doc.metadata.get("docling_json_path")
        if not json_path_raw:
            continue

        json_path = Path(json_path_raw)
        if not json_path.exists():
            continue

        payload = _read_json(json_path)
        if not payload:
            continue

        pictures = payload.get("pictures", []) or []
        if not isinstance(pictures, list) or not pictures:
            continue

        ref_index = _build_ref_index(payload)

        for idx, pic in enumerate(pictures):
            if not isinstance(pic, dict):
                continue
            figures.append(_make_docling_picture_figure(doc, pic, ref_index, idx))

    return figures


def write_figure_manifest(figures: List[FigureArtifact], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(fig) for fig in figures]
    output_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote figure manifest with %d figures to %s", len(figures), output_path)