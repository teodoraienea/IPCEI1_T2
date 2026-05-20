from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

from ibex_rag.schemas import Document
from ibex_rag.utils import normalize_token, tokenize_lexical

COMPONENT_HINTS = [
    "ibex", "rv_core_ibex", "uart", "gpio", "spi_device", "spi_host", "i2c", "rv_timer", "aes",
    "hmac", "kmac", "alert_handler", "otp_ctrl", "flash_ctrl", "clkmgr", "pwrmgr", "pinmux",
    "usbdev", "adc_ctrl", "csrng", "entropy_src", "rom_ctrl", "keymgr", "otbn", "sram_ctrl", "lc_ctrl",
]

DOC_TYPE_PATTERNS = {
    "register": ["register", "registers", "csr", "field descriptions", "memory map", "reg_top"],
    "guide": ["guide", "programmer", "programming", "software interface"],
    "theory": ["theory", "overview", "architecture", "design details"],
    "interface": ["interface", "signals", "protocol"],
    "spec": ["specification", "reference", "reference manual"],
    "dv": ["dv", "verification", "coverage", "testplan"],
    "checklist": ["checklist"],
}


def infer_source_scope(path: str) -> List[str]:
    parts = [normalize_token(part) for part in Path(path).as_posix().split("/") if part]
    return [p for p in parts if p and p not in {"docs", "doc", "ip", "hw", "sw", "md", "html", "pdf"}]


def infer_component_scope(path: str, text: str) -> List[str]:
    path_l = path.lower()
    intro = text[:4000].lower()
    found: List[str] = []
    for hint in COMPONENT_HINTS:
        if f"/{hint}/" in path_l or hint in Path(path_l).name or re.search(rf"\b{re.escape(hint)}\b", intro):
            found.append(hint)
    return found or ["unknown"]


def infer_doc_type(path: str, file_name: str, text: str) -> str:
    haystack = f"{path}\n{file_name}\n{text[:5000]}".lower()
    scores: Dict[str, int] = {}
    for doc_type, patterns in DOC_TYPE_PATTERNS.items():
        scores[doc_type] = sum(1 for pattern in patterns if pattern in haystack)
    if text.count("|") >= 8 and any(term in haystack for term in ["bit", "field", "offset", "address"]):
        scores["register"] = scores.get("register", 0) + 2
    best = max(scores.items(), key=lambda item: item[1], default=("general", 0))
    return best[0] if best[1] > 0 else "general"


def infer_authority_level(doc_type: str, path: str) -> int:
    path_l = path.lower()
    if doc_type in {"register", "spec", "interface"}:
        return 3
    if doc_type in {"guide", "theory"}:
        return 2
    if "dv" in path_l or doc_type == "dv":
        return 1
    return 1


def infer_content_type(text: str) -> str:
    text_l = text.lower()
    lines = text.splitlines()
    pipe_lines = sum(1 for line in lines if "|" in line)
    if "```" in text:
        return "code"
    if pipe_lines >= 2:
        if any(token in text_l for token in ["bit", "field", "offset", "address", "reset"]):
            return "register_table"
        return "table"
    if re.search(r"^\s*[-*]\s+", text, re.MULTILINE):
        return "list"
    if any(token in text_l for token in ["state", "fsm", "pipeline stage"]) and len(lines) < 40:
        return "overview"
    return "paragraph"


def build_document_metadata(document: Document) -> Document:
    source_scope = infer_source_scope(document.source)
    component_scope = infer_component_scope(document.source, document.text)
    doc_type = infer_doc_type(document.source, document.file_name, document.text)
    authority_level = infer_authority_level(doc_type, document.source)
    enriched = dict(document.metadata)
    enriched.update(
        {
            "source_scope": source_scope,
            "component_scope": component_scope,
            "doc_type": doc_type,
            "authority_level": authority_level,
            "lexical_terms": tokenize_lexical(document.title or document.file_name),
        }
    )
    document.source_scope = source_scope
    document.metadata = enriched
    return document
