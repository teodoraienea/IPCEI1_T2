from __future__ import annotations

from typing import Dict, List

from ibex_rag.config import AppConfig
from ibex_rag.indexing.bm25_index import FieldAwareBM25Index
from ibex_rag.schemas import Chunk, RetrievalHit, RoutingDecision


class BM25Retriever:
    def __init__(self, config: AppConfig, index: FieldAwareBM25Index) -> None:
        self.config = config
        self.index = index

    def _matches_filters(self, chunk: Chunk, decision: RoutingDecision) -> bool:
        filters = decision.filters
        for key, value in filters.items():
            candidate = getattr(chunk, key, None) or chunk.metadata.get(key)
            if isinstance(value, list):
                if isinstance(candidate, list):
                    if not set(value) & set(candidate):
                        return False
                elif candidate not in value:
                    return False
            elif candidate != value:
                return False
        return True

    def retrieve(self, query: str, decision: RoutingDecision, top_k: int | None = None) -> List[RetrievalHit]:
        scores = self.index.score(query)
        chunk_by_id: Dict[str, Chunk] = self.index.chunk_by_id
        limit = top_k or self.config.retrieval.bm25_top_k
        hits: List[RetrievalHit] = []
        for rank, (chunk_id, score) in enumerate(sorted(scores.items(), key=lambda item: item[1], reverse=True), start=1):
            chunk = chunk_by_id[chunk_id]
            if not self._matches_filters(chunk, decision):
                continue
            hits.append(RetrievalHit(chunk=chunk, retriever="bm25", rank=rank, score=float(score), raw_score=float(score)))
            if len(hits) >= limit:
                break
        return hits
