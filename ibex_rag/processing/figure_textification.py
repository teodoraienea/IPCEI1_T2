from __future__ import annotations

import re
from pathlib import Path
from typing import List

from ibex_rag.schemas import FigureArtifact

class FigureTextifier:
    def textify(self, fig: FigureArtifact) -> FigureArtifact:
        raise NotImplementedError
    
class NoOpVLMTextifier(FigureTextifier):
    def textify(self, fig: FigureArtifact) -> FigureArtifact:
        return fig

def _normalize_whitespace(text: str) -> str:
    text = text.replace("<!-- image -->", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _classify_diagram_type(fig: FigureArtifact) -> str:
    text = "\n".join([
        fig.file_name or "",
        fig.figure_label or "",
        fig.caption or "",
        fig.nearby_text or "",
        fig.ocr_text or "",
        fig.extracted_text or "",
        fig.vlm_description or "",
        " ".join(fig.visible_labels or []),
        " ".join(fig.section_path or []),
    ]).lower()

    if "pipeline" in text or {"if", "id", "ex", "wb"} <= set(text.replace("\n", " ").split()):
        return "pipeline_diagram"

    if any(x in text for x in ["waveform", "timing", "clock cycle", "cycle"]):
        return "timing_diagram"

    if any(x in text for x in ["ready", "valid", "awvalid", "awready", "wvalid", "wready", "handshake"]):
        return "interface_diagram"

    if any(x in text for x in ["state", "fsm", "transition"]):
        return "state_machine"

    if any(x in text for x in ["memory map", "address map"]):
        return "memory_map"

    if any(x in text for x in ["register", "csr", "field", "offset", "bit layout"]):
        return "register_layout"

    if any(x in text for x in ["block diagram", "architecture", "top level", "datapath"]):
        return "block_diagram"

    if any(x in text for x in ["flow", "sequence"]):
        return "flowchart"

    return "unknown"


def _infer_title(fig: FigureArtifact) -> str:
    if fig.caption:
        return fig.caption
    if fig.figure_label and fig.figure_label.lower() != "picture":
        return fig.figure_label
    return Path(fig.file_name).stem.replace("_", " ").replace("-", " ").strip()


def _build_summary_text(fig: FigureArtifact) -> str:
    parts = []

    parts.append(f"Figure ID: {fig.figure_id}")
    parts.append(f"Source document: {fig.source_document_path or fig.source}")
    parts.append(f"Source image: {fig.image_path or 'not available'}")
    parts.append(f"Section: {' > '.join(fig.section_path or ['Figure'])}")
    parts.append(f"Diagram type: {fig.diagram_type or 'unknown'}")

    if fig.caption:
        parts.append(f"Caption: {fig.caption}")

    if fig.visible_labels:
        parts.append(f"Visible labels: {', '.join(fig.visible_labels)}")

    if fig.ocr_text:
        parts.append(f"OCR text: {fig.ocr_text}")

    if fig.vlm_description:
        parts.append(f"Technical description: {fig.vlm_description}")

    if fig.nearby_text:
        parts.append(f"Linked text: {_normalize_whitespace(fig.nearby_text)}")

    if fig.vlm_uncertain_items:
        parts.append(f"Uncertain visual items: {', '.join(fig.vlm_uncertain_items)}")

    return _normalize_whitespace("\n".join(parts))


def textify_figures(figures: List[FigureArtifact]) -> List[FigureArtifact]:
    enriched: List[FigureArtifact] = []

    for fig in figures:
        fig.diagram_type = _classify_diagram_type(fig)
        fig.summary_text = _build_summary_text(fig)
        enriched.append(fig)

    return enriched


def run_ocr(image_path: str) -> str:
    try:
        import easyocr
    except ImportError:
        return ""

    try:
        reader = easyocr.Reader(["en"], gpu=False)
        results = reader.readtext(image_path, detail=0)
        return "\n".join(str(x) for x in results if str(x).strip())
    except Exception:
        return ""