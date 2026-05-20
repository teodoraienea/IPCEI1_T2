from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List

from ibex_rag.schemas import QueryAnalysis, RetrievalHit, RoutingDecision
from ibex_rag.utils import tokenize_lexical


def _entity_overlap(query_entities: List[str], hit: RetrievalHit) -> float:
    if not query_entities:
        return 0.0
    haystack = " ".join([
        hit.chunk.text,
        hit.chunk.section_title,
        " > ".join(hit.chunk.section_path),
        hit.chunk.file_name,
        " ".join(hit.chunk.entity_mentions),
        " ".join(hit.chunk.component_scope),
        " ".join(hit.chunk.source_scope),
    ]).lower()
    matched = 0
    for entity in query_entities:
        variants = {entity, entity.replace("_", ""), entity.replace("_", "-"), entity.replace("_", ".")}
        if any(variant and variant in haystack for variant in variants):
            matched += 1
    return matched / max(1, len(query_entities))


class ReciprocalRankFusion:
    def __init__(self, k: int = 60) -> None:
        self.k = k

    def fuse(
        self,
        analysis: QueryAnalysis,
        decision: RoutingDecision,
        result_sets: Iterable[List[RetrievalHit]],
        top_k: int,
    ) -> List[RetrievalHit]:
        by_chunk: Dict[str, RetrievalHit] = {}
        fused_scores: Dict[str, float] = defaultdict(float)

        for hits in result_sets:
            for hit in hits:
                fused_scores[hit.chunk.chunk_id] += 1.0 / (self.k + hit.rank)
                by_chunk.setdefault(hit.chunk.chunk_id, hit)

        final_hits: List[RetrievalHit] = []
        for chunk_id, hit in by_chunk.items():
            bonus = 0.0
            entity_overlap = _entity_overlap(analysis.extracted_entities, hit)
            bonus += 0.24 * entity_overlap
            if hit.chunk.doc_type in decision.preferred_doc_types:
                bonus += 0.12
            if hit.chunk.content_type in decision.preferred_content_types:
                bonus += 0.11
            if set(hit.chunk.component_scope) & set(analysis.component_scope_hints):
                bonus += 0.12
            bonus += 0.03 * max(0, hit.chunk.authority_level - 1)
            if analysis.query_type == "register_lookup" and hit.chunk.content_type in {"register_table", "table"}:
                bonus += 0.08
            if analysis.query_type == "explanatory" and hit.chunk.content_type == "paragraph":
                bonus += 0.05
            hit.metadata_bonus = bonus
            hit.fusion_score = fused_scores[chunk_id] + bonus
            hit.debug["entity_overlap"] = entity_overlap
            final_hits.append(hit)

        final_hits.sort(key=lambda item: item.fusion_score, reverse=True)
        return final_hits[:top_k]
