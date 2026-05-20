from __future__ import annotations

from ibex_rag.config import AppConfig
from ibex_rag.processing.entity_extraction import SurfaceEntityExtractor
from ibex_rag.processing.metadata import COMPONENT_HINTS
from ibex_rag.routing.deberta_router import DebertaRouter
from ibex_rag.routing.heuristics import analyze_heuristics
from ibex_rag.routing.llm_router import SmallLLMRouter
from ibex_rag.schemas import QueryAnalysis


class QueryRouter:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.surface = SurfaceEntityExtractor()
        self.deberta = DebertaRouter(config)
        self.llm_router = SmallLLMRouter(config)

    def analyze(self, query: str) -> QueryAnalysis:
        heuristics = analyze_heuristics(query, self.config.routing)
        lexical_entities = self.surface.extract_from_query(query) 
        component_scope_hints = [entity for entity in lexical_entities if entity in COMPONENT_HINTS or entity == "ibex"]
        ambiguity_score = 0.15
        if heuristics.has_comparison_language:
            ambiguity_score += 0.2
        if len(component_scope_hints) == 0:
            ambiguity_score += 0.15
        if len(lexical_entities) <= 1:
            ambiguity_score += 0.1
        hardness_score = 0.25
        if heuristics.has_register_language:
            hardness_score += 0.18
        if heuristics.has_explanatory_language:
            hardness_score += 0.16
        if heuristics.has_hex_constants:
            hardness_score += 0.14
        if heuristics.exact_identifier_density > 0.3:
            hardness_score += 0.08
        analysis = QueryAnalysis(
            raw_query=query,
            normalized_query=query.strip().lower(),
            heuristics=heuristics,
            extracted_entities=lexical_entities,
            query_type=heuristics.likely_query_type,
            answer_type=heuristics.likely_answer_type,
            component_scope_hints=component_scope_hints or ["unknown"],
            source_scope_hints=lexical_entities,
            ambiguity_score=min(ambiguity_score, 0.95),
            hardness_score=min(hardness_score, 0.95),
        )
        return self.deberta.analyze(analysis)

    def route(self, query: str):
        analysis = self.analyze(query)
        decision = self.llm_router.decide(analysis)
        return analysis, decision
