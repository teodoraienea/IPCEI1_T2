from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Dict, List, Optional

from ibex_rag.config import AppConfig
from ibex_rag.processing.metadata import COMPONENT_HINTS
from ibex_rag.schemas import Chunk, QueryAnalysis
from ibex_rag.utils import dedupe_keep_order, normalize_token, tokenize_lexical

logger = logging.getLogger(__name__)

ENTITY_STOPWORDS = {
    "what", "which", "where", "when", "how", "why", "the", "a", "an", "in", "of", "for", "and",
    "or", "to", "from", "on", "at", "is", "are", "be", "do", "does", "did", "with", "register",
    "registers", "field", "fields", "bit", "bits", "table", "address", "addresses",
}

try:  # pragma: no cover
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
except ImportError:  # pragma: no cover
    AutoModelForSequenceClassification = None
    AutoTokenizer = None
    pipeline = None


class SurfaceEntityExtractor:
    def extract_from_text(self, text: str, hints: Optional[List[str]] = None) -> List[str]:
        candidates: List[str] = []
        sources = [text[:1000]]
        if hints:
            sources.append(" ".join(hints))
        for source in sources:
            for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_./-]{1,48}", source):
                norm = normalize_token(token)
                if len(norm) < 2 or norm in ENTITY_STOPWORDS:
                    continue
                candidates.append(norm)
        return dedupe_keep_order(candidates)

    def extract_from_query(self, query: str) -> List[str]:
        entities: List[str] = []
        for token in tokenize_lexical(query):
            norm = normalize_token(token)
            if norm in ENTITY_STOPWORDS or len(norm) < 2 or norm.isdigit():
                continue
            entities.append(norm)
        return dedupe_keep_order(entities)[:16]


class DebertaQueryModule:
    """Production-style wrapper for DeBERTa inference.

    In the absence of fine-tuned checkpoints, this module falls back to lexical heuristics
    but keeps the runtime contract stable.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.surface = SurfaceEntityExtractor()
        self.classifier = None
        if config.models.enable_deberta and pipeline is not None:
            try:
                tokenizer = AutoTokenizer.from_pretrained(config.models.deberta_query_model)
                model = AutoModelForSequenceClassification.from_pretrained(config.models.deberta_query_model)
                self.classifier = pipeline(
                    "text-classification",
                    model=model,
                    tokenizer=tokenizer,
                    top_k=None,
                    device=config.models.device,
                )
            except Exception as exc:  # pragma: no cover
                logger.warning("Falling back from DeBERTa query model: %s", exc)

    def enrich_query(self, analysis: QueryAnalysis) -> Dict[str, object]:
        entities = self.surface.extract_from_query(analysis.raw_query)
        component_hints = [entity for entity in entities if entity in COMPONENT_HINTS or entity == "ibex"]
        answer_type = analysis.answer_type
        query_type = analysis.query_type
        confidence = 0.55

        if self.classifier is not None:  # pragma: no cover
            try:
                predictions = self.classifier(analysis.raw_query)
                flat = predictions[0] if predictions and isinstance(predictions[0], list) else predictions
                top = sorted(flat, key=lambda item: item["score"], reverse=True)[0]
                label = str(top["label"]).lower()
                confidence = float(top["score"])
                if any(term in label for term in ["register", "lookup", "location"]):
                    query_type = "register_lookup"
                    answer_type = "table"
                elif any(term in label for term in ["explain", "behavior", "definition"]):
                    query_type = "explanatory"
                    answer_type = "paragraph"
            except Exception as exc:
                logger.warning("DeBERTa inference failed, keeping heuristic outputs: %s", exc)

        return {
            "entities": entities,
            "query_type": query_type,
            "answer_type": answer_type,
            "component_scope_hints": dedupe_keep_order(component_hints + analysis.component_scope_hints),
            "confidence": confidence,
        }


def annotate_chunks_with_entities(chunks: List[Chunk], extractor: Optional[SurfaceEntityExtractor] = None) -> List[Chunk]:
    extractor = extractor or SurfaceEntityExtractor()
    for chunk in chunks:
        hints = list(chunk.section_path) + [chunk.file_name] + chunk.component_scope + chunk.source_scope
        chunk.entity_mentions = extractor.extract_from_text(chunk.text, hints=hints)
    return chunks


def chunk_entity_frequency(chunks: List[Chunk]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for chunk in chunks:
        counter.update(chunk.entity_mentions)
    return dict(counter)
