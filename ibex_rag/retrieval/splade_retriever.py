from __future__ import annotations

from typing import List

from ibex_rag.config import AppConfig
from ibex_rag.indexing.splade_index import SPLADESparseIndex
from ibex_rag.schemas import RetrievalHit, RoutingDecision


class SPLADERetriever:
    def __init__(self, config: AppConfig, index: SPLADESparseIndex) -> None:
        self.config = config
        self.index = index

    def retrieve(self, query: str, decision: RoutingDecision, top_k: int | None = None) -> List[RetrievalHit]:
        scores = self.index.search(query=query, top_k=top_k or self.config.retrieval.splade_top_k)
        hits: List[RetrievalHit] = []
        for rank, (chunk_id, score) in enumerate(scores.items(), start=1):
            chunk = self.index.chunk_by_id[chunk_id]
            ok = True
            for key, value in decision.filters.items():
                candidate = getattr(chunk, key, None) or chunk.metadata.get(key)
                if isinstance(value, list):
                    if isinstance(candidate, list):
                        if not set(value) & set(candidate):
                            ok = False
                            break
                    elif candidate not in value:
                        ok = False
                        break
                elif candidate != value:
                    ok = False
                    break
            if ok:
                hits.append(RetrievalHit(chunk=chunk, retriever="splade", rank=rank, score=float(score), raw_score=float(score)))
        return hits
