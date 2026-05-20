from __future__ import annotations

import re
from typing import List

from ibex_rag.config import RoutingConfig
from ibex_rag.schemas import QueryHeuristics
from ibex_rag.utils import tokenize_lexical

HEX_RE = re.compile(r"0x[0-9a-fA-F]+") # Match hexadecimal constants, with word boundaries to reduce false positives
IDENTIFIER_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_./-]{2,}") # Match words that look like identifiers, with a minimum length of 3 characters to reduce noise

VISUAL_TERMS = [
    "figure", "diagram", "image", "shown", "pipeline diagram",
    "block diagram", "timing diagram", "waveform", "architecture",
    "datapath", "data path", "control path", "flow", "state machine",
    "fsm", "handshake", "ready", "valid", "interconnect"
]

def _count_matches(query: str, patterns: List[str]) -> int:
    q = query.lower()
    return sum(1 for pattern in patterns if pattern in q)


def analyze_heuristics(query: str, routing: RoutingConfig) -> QueryHeuristics:
    tokens = tokenize_lexical(query)
    identifiers = IDENTIFIER_RE.findall(query)
    exact_identifier_density = len(identifiers) / max(1, len(tokens))
    has_register = _count_matches(query, routing.register_terms) > 0
    has_explanatory = _count_matches(query, routing.explanatory_terms) > 0
    has_comparison = _count_matches(query, routing.comparison_terms) > 0
    has_hex = bool(HEX_RE.search(query))
    has_visual = _count_matches(query, VISUAL_TERMS) > 0

    likely_answer_type = "table" if has_register or has_hex else "paragraph"
    likely_query_type = (
        "visual_explanation" if has_visual
        else "register_lookup" if has_register or has_hex
        else "explanatory" if has_explanatory
        else "general"
    )

    lexical_entities = []
    for identifier in identifiers:
        norm = identifier.lower().replace("-", "_")
        if len(norm) > 1:
            lexical_entities.append(norm)

    return QueryHeuristics(
        exact_identifier_density=exact_identifier_density,
        has_register_language=has_register,
        has_hex_constants=has_hex,
        has_explanatory_language=has_explanatory,
        has_comparison_language=has_comparison,
        likely_answer_type=likely_answer_type,
        likely_query_type=likely_query_type,
        lexical_entities=lexical_entities,
        has_visual_language=has_visual,
    )
