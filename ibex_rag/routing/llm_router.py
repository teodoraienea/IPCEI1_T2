from __future__ import annotations

import json
import logging
from typing import Any, Dict

from ibex_rag.config import AppConfig
from ibex_rag.schemas import QueryAnalysis, RoutingDecision
from ibex_rag.utils import safe_json_loads

logger = logging.getLogger(__name__)

try:  # pragma: no cover
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None


class SmallLLMRouter:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.client = OpenAI() if (config.models.enable_small_llm_router and OpenAI is not None) else None

    def _fallback(self, analysis: QueryAnalysis) -> RoutingDecision:
        is_hard = analysis.hardness_score >= self.config.retrieval.rerank_hardness_threshold or analysis.ambiguity_score > 0.45
        preferred_doc_types = ["register"] if analysis.query_type == "register_lookup" else ["guide", "theory", "spec"]
        preferred_content = ["register_table", "table"] if analysis.answer_type == "table" else ["paragraph", "overview", "list"]
        filters: Dict[str, Any] = {}
        if (
            analysis.component_scope_hints
            and analysis.component_scope_hints != ["unknown"]
            and analysis.hardness_score > 0.75
            and analysis.ambiguity_score < 0.25
        ):
            filters["component_scope"] = analysis.component_scope_hints
        candidate_depth = self.config.retrieval.candidate_depth_hard if is_hard else self.config.retrieval.candidate_depth_easy
        confidence = 0.62 + min(0.25, analysis.hardness_score * 0.1)
        return RoutingDecision(
            retrieval_mode="hybrid_sparse_register_bias" if analysis.query_type == "register_lookup" else "hybrid_sparse_explanatory",
            filters=filters,
            preferred_doc_types=preferred_doc_types,
            preferred_content_types=preferred_content,
            candidate_depth=candidate_depth,
            use_colbert_reranking=is_hard and self.config.models.enable_colbert,
            need_parent_context=analysis.query_type in {"explanatory", "comparison"},
            hardness_level="hard" if is_hard else "easy",
            confidence=min(confidence, 0.92),
            notes=["fallback_router"],
        )

    def decide(self, analysis: QueryAnalysis) -> RoutingDecision:
        if self.client is None:
            return self._fallback(analysis)

        prompt = {
            "query": analysis.raw_query,
            "heuristics": analysis.heuristics.__dict__,
            "entities": analysis.extracted_entities,
            "query_type": analysis.query_type,
            "answer_type": analysis.answer_type,
            "component_scope_hints": analysis.component_scope_hints,
            "source_scope_hints": analysis.source_scope_hints,
            "instructions": {
                "return_json_only": True,
                "fields": [
                    "retrieval_mode", "filters", "preferred_doc_types", "preferred_content_types", "candidate_depth",
                    "use_colbert_reranking", "need_parent_context", "hardness_level", "confidence", "notes",
                ],
            },
        }
        try:  # pragma: no cover
            response = self.client.responses.create(
                model=self.config.models.small_llm_model,
                input=[
                    {"role": "system", "content": "You are a hardware-doc query router. Return JSON only."},
                    {"role": "user", "content": json.dumps(prompt)},
                ],
            )
            text = response.output_text
            parsed = safe_json_loads(text)
            return RoutingDecision(**parsed)
        except Exception as exc:
            logger.warning("Small LLM router failed, using fallback: %s", exc)
            return self._fallback(analysis)
