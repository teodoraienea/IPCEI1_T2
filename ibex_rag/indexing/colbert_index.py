from __future__ import annotations

import logging
from typing import Dict, Iterable, List

from ibex_rag.config import AppConfig
from ibex_rag.schemas import Chunk
from ibex_rag.utils import tokenize_lexical

logger = logging.getLogger(__name__)


class ColBERTIndex:
    """Stores lightweight late-interaction representations.

    This keeps a stable integration point for a real ColBERTv2 index while remaining usable
    with a deterministic lexical token backend in environments without model artifacts.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.chunk_by_id: Dict[str, Chunk] = {}
        self.token_representations: Dict[str, List[str]] = {}
        self.backend = "fallback"
        if config.models.enable_colbert:
            try:  # pragma: no cover
                import ragatouille  # type: ignore  # noqa: F401
                self.backend = "ragatouille"
            except Exception:
                logger.info("RAGatouille not installed; using fallback ColBERT index.")

    def build(self, chunks: Iterable[Chunk]) -> None:
        self.chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.token_representations = {
            chunk.chunk_id: tokenize_lexical(" ".join([chunk.section_title, chunk.file_name, chunk.text]))
            for chunk in self.chunk_by_id.values()
        }
