from __future__ import annotations

import logging
import math
from collections import Counter
from typing import List

from ibex_rag.config import AppConfig
from ibex_rag.indexing.colbert_index import ColBERTIndex
from ibex_rag.schemas import RetrievalHit
from ibex_rag.utils import tokenize_lexical

logger = logging.getLogger(__name__)


class ColBERTReranker:
    def __init__(self, config: AppConfig, index: ColBERTIndex) -> None:
        self.config = config
        self.index = index

    def enabled(self) -> bool:
        return self.config.models.enable_colbert

    def _fallback_colbert_score(self, query: str, hit: RetrievalHit) -> float:
        q_tokens = tokenize_lexical(query)
        d_tokens = self.index.token_representations.get(hit.chunk.chunk_id, [])
        if not q_tokens or not d_tokens:
            return hit.fusion_score
        d_counter = Counter(d_tokens)
        token_scores = []
        for token in q_tokens:
            matched = d_counter.get(token, 0)
            token_scores.append(math.log1p(matched))
        return hit.fusion_score + (sum(token_scores) / max(1, len(q_tokens)))

    def rerank(self, query: str, hits: List[RetrievalHit], top_n: int | None = None) -> List[RetrievalHit]:
        if not hits:
            return hits
        limit = top_n or self.config.retrieval.rerank_top_n
        reranked_pool = hits[:limit]
        remainder = hits[limit:]
        for hit in reranked_pool:
            hit.debug["pre_rerank_fusion"] = hit.fusion_score
            hit.fusion_score = self._fallback_colbert_score(query, hit)
            hit.debug["colbert_backend"] = self.index.backend
        reranked_pool.sort(key=lambda item: item.fusion_score, reverse=True)
        return reranked_pool + remainder
