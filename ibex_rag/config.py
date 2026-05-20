from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from dotenv import load_dotenv
load_dotenv()

def env_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}

@dataclass(slots=True)
class ModelConfig:
    """Names and toggles for retrieval and generation models."""

    deberta_entity_model: str = os.getenv("IBEX_DEBERTA_ENTITY_MODEL", "microsoft/deberta-v3-base")
    deberta_query_model: str = os.getenv("IBEX_DEBERTA_QUERY_MODEL", "microsoft/deberta-v3-small")
    small_llm_model: str = os.getenv("IBEX_SMALL_LLM_MODEL", "gpt-5.4-mini")
    final_llm_model: str = os.getenv("IBEX_FINAL_LLM_MODEL", "gpt-5.4")
    final_llm_base_url: Optional[str] = os.getenv("IBEX_FINAL_LLM_BASE_URL")
    final_llm_api_key: str = os.getenv("IBEX_FINAL_LLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    final_llm_max_tokens: int = int(os.getenv("IBEX_FINAL_LLM_MAX_TOKENS", "1000"))
    dense_embedding_model: str = os.getenv("IBEX_DENSE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    splade_model: str = os.getenv("IBEX_SPLADE_MODEL", "naver/splade-cocondenser-ensembledistil")
    colbert_model: str = os.getenv("IBEX_COLBERT_MODEL", "colbert-ir/colbertv2.0")
    enable_deberta: bool = os.getenv("IBEX_ENABLE_DEBERTA", "1") == "1"
    enable_small_llm_router: bool = os.getenv("IBEX_ENABLE_SMALL_LLM_ROUTER", "0") == "1"
    enable_final_llm: bool = os.getenv("IBEX_ENABLE_FINAL_LLM", "0") == "1"
    enable_splade_hf: bool = os.getenv("IBEX_ENABLE_SPLADE_HF", "0") == "1"
    enable_colbert: bool = os.getenv("IBEX_ENABLE_COLBERT", "0") == "1"
    device: str = os.getenv("IBEX_MODEL_DEVICE", "cpu")


@dataclass(slots=True)
class RetrievalConfig:
    bm25_top_k: int = int(os.getenv("IBEX_BM25_TOP_K", "30"))
    splade_top_k: int = int(os.getenv("IBEX_SPLADE_TOP_K", "30"))
    fusion_top_k: int = int(os.getenv("IBEX_FUSION_TOP_K", "40"))
    rerank_top_n: int = int(os.getenv("IBEX_RERANK_TOP_N", "15"))
    final_top_k: int = int(os.getenv("IBEX_FINAL_TOP_K", "8"))
    candidate_depth_easy: int = int(os.getenv("IBEX_CANDIDATE_DEPTH_EASY", "20"))
    candidate_depth_hard: int = int(os.getenv("IBEX_CANDIDATE_DEPTH_HARD", "40"))
    rerank_hardness_threshold: float = float(os.getenv("IBEX_RERANK_HARDNESS_THRESHOLD", "0.58"))
    token_budget: int = int(os.getenv("IBEX_TOKEN_BUDGET", "2400"))
    parent_window: int = int(os.getenv("IBEX_PARENT_WINDOW", "1"))
    bm25_field_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "text": 1.0,
            "display_text": 0.9,
            "section_title": 1.2,
            "section_path": 1.1,
            "file_name": 1.15,
            "entity_mentions": 1.25,
            "component_scope": 1.25,
            "source_scope": 1.05,
        }
    )
    enabled_retrievers: List[str] = field(default_factory=lambda: ["bm25", "splade"])
    enable_figure_retrieval: bool = os.getenv("IBEX_ENABLE_FIGURE_RETRIEVAL", "1") == "1"
    figure_top_k: int = int(os.getenv("IBEX_FIGURE_TOP_K", "5"))
    max_figure_context_items: int = int(os.getenv("IBEX_MAX_FIGURE_CONTEXT_ITEMS", "2"))


@dataclass(slots=True)
class RoutingConfig:
    register_terms: List[str] = field(
        default_factory=lambda: [
            "register", "registers", "csr", "csrs", "field", "fields", "bit", "bits",
            "address", "offset", "memory map", "reset value", "reset default",
        ]
    )
    explanatory_terms: List[str] = field(
        default_factory=lambda: [
            "how", "why", "what happens", "behavior", "behaviour", "explain",
            "describe", "overview", "sequence", "flow",
        ]
    )
    comparison_terms: List[str] = field(default_factory=lambda: ["compare", "difference", "versus", "vs", "tradeoff"])
    register_content_bias: List[str] = field(default_factory=lambda: ["table", "register_table", "field_table"])
    explanation_content_bias: List[str] = field(default_factory=lambda: ["paragraph", "list", "overview"])
    authoritative_doc_types: List[str] = field(default_factory=lambda: ["register", "spec", "reference", "interface"])


@dataclass(slots=True)
class StorageConfig:
    qdrant_url: Optional[str] = os.getenv("QDRANT_URL")
    qdrant_api_key: Optional[str] = os.getenv("QDRANT_API_KEY")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "ibex_chunks_v1")
    qdrant_dense_collection: str = os.getenv("QDRANT_DENSE_COLLECTION", "ibex_dense_v1")
    local_cache_dir: Path = Path(os.getenv("IBEX_CACHE_DIR", ".ibex_cache"))
    persist_chunk_manifest: bool = os.getenv("IBEX_PERSIST_CHUNK_MANIFEST", "1") == "1"
    corpus_chunks_path: Path = Path(os.getenv("IBEX_CORPUS_CHUNKS_PATH", ".ibex_cache/corpus_chunks.json"))
    figure_manifest_path: Path = Path(os.getenv("IBEX_FIGURE_MANIFEST_PATH", ".ibex_cache/figure_manifest.json"))
    figure_chunks_path: Path = Path(os.getenv(
        "IBEX_FIGURE_CHUNKS_PATH",
        ".ibex_cache/figure_chunks.json"
    ))

    qdrant_figure_collection: str = os.getenv(
        "QDRANT_FIGURE_COLLECTION",
        "ibex_figures_v1"
    )


@dataclass(slots=True)
class LoaderConfig:
    docs_path: Path = Path(os.getenv("IBEX_DOCS_PATH", "docs/raw"))
    enabled_source_loaders: List[str] = field(
        default_factory=lambda: [item.strip() for item in os.getenv("IBEX_ENABLED_SOURCE_LOADERS", "markdown").split(",") if item.strip()]
    )
    glob_patterns: Dict[str, str] = field(
        default_factory=lambda: {
            "markdown": "**/*.*",
            "docling": "**/*.*",
        }
    )
    docling_exports_path: Path = Path(os.getenv("DOCLING_EXPORTS_PATH", ".ibex_cache/docling_exports"))
    save_docling_exports: bool = os.getenv("IBEX_SAVE_DOCLING_EXPORTS", "1") == "1"
    enable_figure_extraction: bool = os.getenv("IBEX_ENABLE_FIGURE_EXTRACTION", "1") == "1"


@dataclass(slots=True)
class AppConfig:
    models: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    loaders: LoaderConfig = field(default_factory=LoaderConfig)
    log_level: str = os.getenv("IBEX_LOG_LEVEL", "INFO")

    def configure_logging(self) -> None:
        logging.basicConfig(
            level=getattr(logging, self.log_level.upper(), logging.INFO),
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        self.storage.local_cache_dir.mkdir(parents=True, exist_ok=True)
        self.loaders.docling_exports_path.mkdir(parents=True, exist_ok=True)
        self.storage.corpus_chunks_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage.figure_manifest_path.parent.mkdir(parents=True, exist_ok=True)



def load_config() -> AppConfig:
    cfg = AppConfig()
    cfg.configure_logging()
    return cfg
