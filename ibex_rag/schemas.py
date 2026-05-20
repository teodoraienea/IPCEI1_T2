from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(slots=True)
class Document:
    doc_id: str
    source: str
    source_type: str
    file_name: str
    text: str
    title: Optional[str] = None
    source_scope: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    version: Optional[str] = None


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    source_type: str
    file_name: str
    doc_type: str
    content_type: str
    component_scope: List[str]
    section_title: str
    section_path: List[str]
    heading_level: int
    text: str
    display_text: str
    structured_payload: Optional[Dict[str, Any]] = None
    entity_mentions: List[str] = field(default_factory=list)
    source_scope: List[str] = field(default_factory=list)
    has_table: bool = False
    authority_level: int = 1
    version: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    sibling_chunk_ids: List[str] = field(default_factory=list)
    token_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QueryHeuristics:
    exact_identifier_density: float
    has_register_language: bool
    has_hex_constants: bool
    has_explanatory_language: bool
    has_comparison_language: bool
    likely_answer_type: str
    likely_query_type: str
    lexical_entities: List[str] = field(default_factory=list)
    has_visual_language: bool = False


@dataclass(slots=True)
class QueryAnalysis:
    raw_query: str
    normalized_query: str
    heuristics: QueryHeuristics
    extracted_entities: List[str]
    query_type: str
    answer_type: str
    component_scope_hints: List[str]
    source_scope_hints: List[str]
    ambiguity_score: float
    hardness_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RoutingDecision:
    retrieval_mode: str
    filters: Dict[str, Any]
    preferred_doc_types: List[str]
    preferred_content_types: List[str]
    candidate_depth: int
    use_colbert_reranking: bool
    need_parent_context: bool
    hardness_level: str
    confidence: float
    notes: List[str] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalHit:
    chunk: Chunk
    retriever: str
    rank: int
    score: float
    raw_score: float
    metadata_bonus: float = 0.0
    fusion_score: float = 0.0
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AssembledContextItem:
    chunk_id: str
    text: str
    source: str
    file_name: str
    section_path: List[str]
    content_type: str
    doc_type: str
    provenance: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AssembledContext:
    query: str
    items: List[AssembledContextItem]
    total_estimated_tokens: int
    truncated: bool
    provenance: List[Dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class EvidenceReference:
    chunk_id: str
    file_name: str
    section_path: List[str]
    source: str


@dataclass(slots=True)
class GeneratedAnswer:
    answer_text: str
    citations: List[EvidenceReference]
    grounded: bool
    not_found: bool
    used_model: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FigureArtifact:
    figure_id: str
    doc_id: str
    source: str
    file_name: str
    page_number: Optional[int]
    figure_label: Optional[str]
    caption: Optional[str]

    nearby_text: str
    extracted_text: str
    summary_text: str
    image_path: Optional[str]

    section_path: List[str] = field(default_factory=list)
    component_scope: List[str] = field(default_factory=list)
    source_scope: List[str] = field(default_factory=list)
    diagram_type: Optional[str] = None

    source_document_path: Optional[str] = None
    figure_reference_text: Optional[str] = None
    nearby_text_before: str = ""
    nearby_text_after: str = ""
    linked_chunk_ids: List[str] = field(default_factory=list)

    ocr_text: str = ""
    visible_labels: List[str] = field(default_factory=list)
    vlm_description: str = ""
    vlm_uncertain_items: List[str] = field(default_factory=list)

    metadata: Dict[str, Any] = field(default_factory=dict)
    

@dataclass(slots=True)
class TableArtifact:
    table_id: str
    doc_id: str
    source: str
    file_name: str
    page_number: Optional[int]
    section_path: List[str]
    title: Optional[str]
    markdown: str
    text_summary: str
    component_scope: List[str] = field(default_factory=list)
    source_scope: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)