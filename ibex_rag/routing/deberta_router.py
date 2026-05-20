from __future__ import annotations

from ibex_rag.config import AppConfig
from ibex_rag.processing.entity_extraction import DebertaQueryModule
from ibex_rag.schemas import QueryAnalysis


class DebertaRouter:
    def __init__(self, config: AppConfig) -> None:
        self.module = DebertaQueryModule(config)

    def analyze(self, analysis: QueryAnalysis) -> QueryAnalysis:
        enriched = self.module.enrich_query(analysis)
        analysis.extracted_entities = enriched["entities"]
        analysis.query_type = str(enriched["query_type"])
        analysis.answer_type = str(enriched["answer_type"])
        analysis.component_scope_hints = list(enriched["component_scope_hints"])
        analysis.metadata["deberta_confidence"] = enriched["confidence"]
        return analysis
