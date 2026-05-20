from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List

from ibex_rag.schemas import Chunk
from ibex_rag.utils import tokenize_lexical


@dataclass(slots=True)
class BM25Posting:
    chunk_id: str
    score: float


class FieldAwareBM25Index:
    def __init__(self, field_weights: Dict[str, float]) -> None:
        self.field_weights = field_weights
        self.doc_freq: Counter[str] = Counter()
        self.doc_lengths: Dict[str, float] = {}
        self.avgdl: float = 0.0
        self.chunk_by_id: Dict[str, Chunk] = {}
        self.chunk_field_tokens: Dict[str, Dict[str, List[str]]] = {}
        self.N: int = 0

    def _field_values(self, chunk: Chunk) -> Dict[str, str]:
        return {
            "text": chunk.text,
            "display_text": chunk.display_text,
            "section_title": chunk.section_title,
            "section_path": " > ".join(chunk.section_path),
            "file_name": chunk.file_name,
            "entity_mentions": " ".join(chunk.entity_mentions),
            "component_scope": " ".join(chunk.component_scope),
            "source_scope": " ".join(chunk.source_scope),
        }

    def build(self, chunks: Iterable[Chunk]) -> None:
        self.chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.chunk_field_tokens = {}
        self.doc_freq = Counter()
        self.doc_lengths = {}
        self.N = len(self.chunk_by_id)

        for chunk in self.chunk_by_id.values():
            field_tokens: Dict[str, List[str]] = {}
            weighted_length = 0.0
            unique_terms = set()
            for field_name, field_value in self._field_values(chunk).items():
                tokens = tokenize_lexical(field_value)
                field_tokens[field_name] = tokens
                weighted_length += len(tokens) * self.field_weights.get(field_name, 1.0)
                unique_terms.update(tokens)
            self.chunk_field_tokens[chunk.chunk_id] = field_tokens
            self.doc_lengths[chunk.chunk_id] = max(1.0, weighted_length)
            for term in unique_terms:
                self.doc_freq[term] += 1
        self.avgdl = sum(self.doc_lengths.values()) / max(1, self.N)

    def score(self, query: str, k1: float = 1.5, b: float = 0.75) -> Dict[str, float]:
        query_terms = tokenize_lexical(query)
        scores: Dict[str, float] = defaultdict(float)

        for chunk_id, field_tokens in self.chunk_field_tokens.items():
            doc_len = self.doc_lengths[chunk_id]
            for term in query_terms:
                df = self.doc_freq.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
                weighted_tf = 0.0
                for field_name, tokens in field_tokens.items():
                    tf = Counter(tokens).get(term, 0)
                    if tf:
                        weighted_tf += tf * self.field_weights.get(field_name, 1.0)
                if not weighted_tf:
                    continue
                denom = weighted_tf + k1 * (1 - b + b * doc_len / max(self.avgdl, 1e-9))
                scores[chunk_id] += idf * ((weighted_tf * (k1 + 1)) / denom)
        return dict(scores)
