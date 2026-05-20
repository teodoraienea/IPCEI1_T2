from __future__ import annotations

from typing import Dict, List, Set

from ibex_rag.config import AppConfig
from ibex_rag.schemas import AssembledContext, AssembledContextItem, Chunk, QueryAnalysis, RetrievalHit, RoutingDecision
from ibex_rag.utils import estimate_tokens


class ContextAssembler:
    def __init__(self, config: AppConfig, chunk_lookup: Dict[str, Chunk]) -> None:
        self.config = config
        self.chunk_lookup = chunk_lookup

    def _is_near_duplicate(self, existing: List[AssembledContextItem], candidate: Chunk) -> bool:
        candidate_key = (candidate.file_name, tuple(candidate.section_path), candidate.content_type)
        for item in existing:
            if (item.file_name, tuple(item.section_path), item.content_type) == candidate_key:
                return True
            overlap = len(set(candidate.text[:240].split()) & set(item.text[:240].split()))
            if overlap > 20:
                return True
        return False


    def _component_matches_query(self, chunk: Chunk, analysis: QueryAnalysis) -> bool:
        hints = {h for h in analysis.component_scope_hints if h and h != "unknown"}
        if not hints:
            return True
        haystack = " ".join(
            [
                chunk.file_name,
                chunk.source,
                " ".join(chunk.component_scope),
                " ".join(chunk.source_scope),
                " > ".join(chunk.section_path),
            ]
        ).lower()
        return any(h.lower() in haystack for h in hints)

    def _already_has_component_match(self, items: List[AssembledContextItem], analysis: QueryAnalysis) -> bool:
        hints = {h for h in analysis.component_scope_hints if h and h != "unknown"}
        if not hints:
            return False
        for item in items:
            haystack = " ".join([item.file_name, item.source, " > ".join(item.section_path)]).lower()
            if any(h.lower() in haystack for h in hints):
                return True
        return False

    def assemble(self, query: str, analysis: QueryAnalysis, decision: RoutingDecision, hits: List[RetrievalHit]) -> AssembledContext:
        budget = self.config.retrieval.token_budget
        items: List[AssembledContextItem] = []
        provenance: List[dict] = []
        used_doc_types: Set[str] = set()
        used_content_types: Set[str] = set()
        total = 0
        truncated = False

        for hit in hits:
            chunk = hit.chunk
            if self._is_near_duplicate(items, chunk):
                continue

            # Corpus hygiene at context time: once we already have an on-component
            # evidence item, avoid adding off-component register-table noise that only
            # mentions the queried component in passing (for example OTP fields that
            # mention an Ibex CSR but do not document Ibex interrupt behavior).
            if (
                items
                and self._already_has_component_match(items, analysis)
                and not self._component_matches_query(chunk, analysis)
                and hit.metadata_bonus < 0.30
            ):
                continue
            
            is_figure = chunk.content_type == "figure_text" or chunk.metadata.get("modality") == "figure"
            if analysis.query_type == "register_lookup" and not is_figure and chunk.content_type not in {"register_table", "table", "paragraph"}:
                continue
            if analysis.query_type == "explanatory" and chunk.content_type == "code":
                continue

            bonus_diversity = 0
            if chunk.doc_type not in used_doc_types:
                bonus_diversity += 1
            if chunk.content_type not in used_content_types:
                bonus_diversity += 1
            estimated = estimate_tokens(chunk.display_text)
            if total + estimated > budget:
                truncated = True
                continue
            items.append(
                AssembledContextItem(
                    chunk_id=chunk.chunk_id,
                    text=chunk.display_text,
                    source=chunk.source,
                    file_name=chunk.file_name,
                    section_path=chunk.section_path,
                    content_type=chunk.content_type,
                    doc_type=chunk.doc_type,
                    provenance={
                        "retriever": hit.retriever,
                        "fusion_score": hit.fusion_score,
                        "metadata_bonus": hit.metadata_bonus,
                        "diversity_credit": bonus_diversity,
                    },
                )
            )
            provenance.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "file_name": chunk.file_name,
                    "section_path": chunk.section_path,
                    "score": hit.fusion_score,
                }
            )
            total += estimated
            used_doc_types.add(chunk.doc_type)
            used_content_types.add(chunk.content_type)

            if decision.need_parent_context and chunk.parent_chunk_id and total < budget:
                parent = self.chunk_lookup.get(chunk.parent_chunk_id)
                if parent and not self._is_near_duplicate(items, parent):
                    parent_tokens = estimate_tokens(parent.display_text)
                    if total + parent_tokens <= budget:
                        items.append(
                            AssembledContextItem(
                                chunk_id=parent.chunk_id,
                                text=parent.display_text,
                                source=parent.source,
                                file_name=parent.file_name,
                                section_path=parent.section_path,
                                content_type=parent.content_type,
                                doc_type=parent.doc_type,
                                provenance={"role": "parent_support", "child_chunk_id": chunk.chunk_id},
                            )
                        )
                        total += parent_tokens

            if len(items) >= self.config.retrieval.final_top_k:
                break

        return AssembledContext(query=query, items=items, total_estimated_tokens=total, truncated=truncated, provenance=provenance)
