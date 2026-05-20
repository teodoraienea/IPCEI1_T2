from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List

from ibex_rag.config import AppConfig
from ibex_rag.schemas import Chunk
from ibex_rag.utils import tokenize_lexical

logger = logging.getLogger(__name__)

try:  # pragma: no cover
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
except ImportError:  # pragma: no cover
    torch = None
    AutoModelForMaskedLM = None
    AutoTokenizer = None


class SPLADESparseIndex:
    """Sparse retrieval interface.

    If a real SPLADE checkpoint is available, it uses transformer-based sparse expansion.
    Otherwise it falls back to a deterministic sparse expansion built from lexical variants,
    preserving the same interface and call flow.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.chunk_by_id: Dict[str, Chunk] = {}
        self.postings: Dict[str, Dict[str, float]] = defaultdict(dict)
        self.doc_norms: Dict[str, float] = {}
        self.tokenizer = None
        self.model = None
        self.backend = "fallback"
        if config.models.enable_splade_hf and AutoTokenizer is not None and AutoModelForMaskedLM is not None:
            try:  # pragma: no cover
                self.tokenizer = AutoTokenizer.from_pretrained(config.models.splade_model)
                self.model = AutoModelForMaskedLM.from_pretrained(config.models.splade_model)
                self.backend = "hf"
            except Exception as exc:
                logger.warning("Falling back from SPLADE HF backend: %s", exc)

    def _fallback_sparse_terms(self, text: str, extra_terms: List[str] | None = None) -> Dict[str, float]:
        counter = Counter(tokenize_lexical(text))
        if extra_terms:
            counter.update(extra_terms)
        return {term: 1.0 + math.log1p(freq) for term, freq in counter.items()}

    def _hf_sparse_terms(self, text: str) -> Dict[str, float]:  # pragma: no cover
        assert self.tokenizer is not None and self.model is not None and torch is not None
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            outputs = self.model(**inputs).logits.squeeze(0)
            activations = torch.log1p(torch.relu(outputs)).max(dim=0).values
        weights = {}
        for token_id, weight in enumerate(activations.tolist()):
            if weight <= 0:
                continue
            token = self.tokenizer.convert_ids_to_tokens(token_id)
            if token and token not in {"[PAD]", "[CLS]", "[SEP]"}:
                weights[token.lower()] = float(weight)
        return weights

    def build(self, chunks: Iterable[Chunk]) -> None:
        self.chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.postings = defaultdict(dict)
        self.doc_norms = {}
        for chunk in self.chunk_by_id.values():
            text = "\n".join(
                [
                    chunk.section_title,
                    " > ".join(chunk.section_path),
                    chunk.file_name,
                    " ".join(chunk.entity_mentions),
                    chunk.text,
                ]
            )
            sparse = self._hf_sparse_terms(text) if self.backend == "hf" else self._fallback_sparse_terms(text, chunk.entity_mentions)
            norm = math.sqrt(sum(weight * weight for weight in sparse.values())) or 1.0
            self.doc_norms[chunk.chunk_id] = norm
            for term, weight in sparse.items():
                self.postings[term][chunk.chunk_id] = weight

    def search(self, query: str, top_k: int) -> Dict[str, float]:
        if self.backend == "hf":  # pragma: no cover
            q_sparse = self._hf_sparse_terms(query)
        else:
            q_sparse = self._fallback_sparse_terms(query)
        q_norm = math.sqrt(sum(weight * weight for weight in q_sparse.values())) or 1.0
        scores: Dict[str, float] = defaultdict(float)
        for term, q_weight in q_sparse.items():
            for chunk_id, d_weight in self.postings.get(term, {}).items():
                scores[chunk_id] += q_weight * d_weight
        normalized = {chunk_id: score / (q_norm * self.doc_norms.get(chunk_id, 1.0)) for chunk_id, score in scores.items()}
        return dict(sorted(normalized.items(), key=lambda item: item[1], reverse=True)[:top_k])
