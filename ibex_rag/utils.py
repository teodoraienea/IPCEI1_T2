from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

logger = logging.getLogger(__name__)


def stable_hash(text: str, digits: int = 16) -> str:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return digest[:digits]


def normalize_path(path: str) -> str:
    return Path(path).as_posix()


def compact_whitespace(text: str) -> str:
    return re.sub(r"[ 	]+", " ", text).strip()


def normalize_token(token: str) -> str:
    token = token.strip().lower()
    token = token.replace("-", "_")
    token = re.sub(r"\s+", "_", token) # Replace any remaining whitespace with underscores
    return token


def tokenize_lexical(text: str) -> List[str]:
    text = text.lower()
    base = re.findall(r"[a-zA-Z0-9_:/.-]+", text)
    enriched: List[str] = []
    for tok in base:
        variants = {tok, tok.replace("-", "_"), tok.replace("_", "")}
        if "." in tok:
            variants.update(part for part in tok.split(".") if part)
        if "_" in tok:
            variants.update(part for part in tok.split("_") if part)
        if "/" in tok:
            variants.update(part for part in tok.split("/") if part)
        enriched.extend(v for v in variants if v)
    return enriched


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def safe_json_loads(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.warning("Failed to parse JSON response: %s", text[:400])
        raise


def sliding_pairs(items: Sequence[Any]) -> Iterable[tuple[Any, Any]]:
    for idx in range(len(items) - 1):
        yield items[idx], items[idx + 1]


def dedupe_keep_order(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for value in values:
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def chunk_text_preview(text: str, max_chars: int = 240) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."

def qdrant_point_id(chunk_id: str) -> int:
    # Qdrant expects 64-bit integers for point IDs, so we take the first 16 characters of the chunk_id hash
    # and convert it to an integer. This allows us to have a stable mapping from chunk_id to point ID.
    return int(chunk_id[:16], 16)
