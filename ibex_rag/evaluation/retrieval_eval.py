from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence

from ibex_rag.evaluation.metrics import hit_rate_at_k, mean, ndcg_at_k, recall_at_k, reciprocal_rank


@dataclass(slots=True)
class RetrievalEvalCase:
    query: str
    relevant_chunk_ids: set[str]
    query_type: str = "general"


@dataclass(slots=True)
class RetrievalEvalReport:
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_10: float
    hit_rate_at_5: float
    route_counts: Dict[str, int] = field(default_factory=dict)
    reranker_usage_frequency: float = 0.0
    avg_latency_ms: float = 0.0
    hit_rate_by_query_type: Dict[str, float] = field(default_factory=dict)


class RetrievalEvaluator:
    def evaluate(self, pipeline, cases: Sequence[RetrievalEvalCase]) -> RetrievalEvalReport:
        recall5: List[float] = []
        recall10: List[float] = []
        mrrs: List[float] = []
        ndcgs: List[float] = []
        hits5: List[float] = []
        latencies: List[float] = []
        route_counts: Dict[str, int] = {}
        reranked = 0
        per_type: Dict[str, List[float]] = {}

        for case in cases:
            start = time.perf_counter()
            result = pipeline.ask(case.query)
            latency_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(latency_ms)
            ranked = [prov["chunk_id"] for prov in result["context"].provenance]
            recall5.append(recall_at_k(case.relevant_chunk_ids, ranked, 5))
            recall10.append(recall_at_k(case.relevant_chunk_ids, ranked, 10))
            mrrs.append(reciprocal_rank(case.relevant_chunk_ids, ranked))
            ndcgs.append(ndcg_at_k(case.relevant_chunk_ids, ranked, 10))
            hit = hit_rate_at_k(case.relevant_chunk_ids, ranked, 5)
            hits5.append(hit)
            per_type.setdefault(case.query_type, []).append(hit)
            route = result["route"].retrieval_mode
            route_counts[route] = route_counts.get(route, 0) + 1
            if result["route"].use_colbert_reranking:
                reranked += 1

        return RetrievalEvalReport(
            recall_at_5=mean(recall5),
            recall_at_10=mean(recall10),
            mrr=mean(mrrs),
            ndcg_at_10=mean(ndcgs),
            hit_rate_at_5=mean(hits5),
            route_counts=route_counts,
            reranker_usage_frequency=reranked / len(cases) if cases else 0.0,
            avg_latency_ms=mean(latencies),
            hit_rate_by_query_type={key: mean(values) for key, values in per_type.items()},
        )
