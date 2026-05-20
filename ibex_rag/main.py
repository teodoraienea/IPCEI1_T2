from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from ibex_rag.assembly.context_assembler import ContextAssembler
from ibex_rag.config import AppConfig, load_config
from ibex_rag.generation.answerer import AnswerGenerator
from ibex_rag.indexing.bm25_index import FieldAwareBM25Index
from ibex_rag.indexing.colbert_index import ColBERTIndex
from ibex_rag.indexing.splade_index import SPLADESparseIndex
from ibex_rag.indexing.vector_store import VectorStore
from ibex_rag.ingestion.html_loader import HTMLLoader
from ibex_rag.ingestion.markdown_loader import MarkdownLoader
from ibex_rag.ingestion.pdf_loader import PDFLoader
from ibex_rag.processing.chunking import build_corpus_chunks
from ibex_rag.processing.entity_extraction import SurfaceEntityExtractor, annotate_chunks_with_entities
from ibex_rag.processing.metadata import build_document_metadata
from ibex_rag.retrieval.bm25_retriever import BM25Retriever
from ibex_rag.retrieval.colbert_reranker import ColBERTReranker
from ibex_rag.retrieval.fusion import ReciprocalRankFusion
from ibex_rag.retrieval.splade_retriever import SPLADERetriever
from ibex_rag.routing.query_router import QueryRouter
from ibex_rag.schemas import Chunk, Document
from ibex_rag.utils import normalize_path
from ibex_rag.ingestion.audit import write_ingestion_audit
from ibex_rag.ingestion.docling_loader import DoclingLoader
from ibex_rag.processing.figure_extraction import (
    extract_figures_from_documents,
    write_figure_manifest,
)
from ibex_rag.processing.figure_textification import textify_figures
from ibex_rag.processing.figure_chunking import build_figure_chunks

logger = logging.getLogger(__name__)

IMAGE_ONLY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".svg"
}

class IbexRAGPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.router = QueryRouter(config)
        self.answerer = AnswerGenerator(config)
        self.surface_entities = SurfaceEntityExtractor() 
        self.vector_store = VectorStore(config)
        self.loaders = {
            "markdown": MarkdownLoader(),
            "docling": DoclingLoader(
                exports_dir=self.config.loaders.docling_exports_path,
                save_exports=self.config.loaders.save_docling_exports,
            ),
        }
        self.documents: List[Document] = []
        self.chunks: List[Chunk] = []
        self.chunk_lookup: Dict[str, Chunk] = {}
        self.figures = []

        self.bm25_index = FieldAwareBM25Index(config.retrieval.bm25_field_weights)
        self.splade_index = SPLADESparseIndex(config)
        self.colbert_index = ColBERTIndex(config)

        self.bm25 = BM25Retriever(config, self.bm25_index)
        self.splade = SPLADERetriever(config, self.splade_index)

        # Separate figure / diagram retrieval lane.
        # These chunks are loaded from figure_chunks.json and indexed separately.
        self.figure_chunks: List[Chunk] = []
        self.figure_chunk_lookup: Dict[str, Chunk] = {}
        self.figure_bm25_index = FieldAwareBM25Index(config.retrieval.bm25_field_weights)
        self.figure_bm25 = BM25Retriever(config, self.figure_bm25_index)

        self.fusion = ReciprocalRankFusion()
        self.reranker = ColBERTReranker(config, self.colbert_index)
        self.assembler: ContextAssembler | None = None


    def _save_corpus_chunks(self) -> None:
        """Persist retrieval-ready chunks.

        This is intentionally separate from Docling export/cache artifacts. Query-only
        mode should load this file and rebuild lightweight in-memory indexes from it,
        without touching raw documents or re-running Docling.
        """
        path = self.config.storage.corpus_chunks_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([asdict(chunk) for chunk in self.chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Saved %d retrieval chunks to %s", len(self.chunks), path)

    def load_indexed_state(self) -> None:
        """Load already-built corpus chunks and rebuild query-time indexes only.

        This does not read docs/raw, does not run Docling, does not extract figures,
        and does not recreate or upload to Qdrant.
        """
        path = self.config.storage.corpus_chunks_path
        if not path.exists():
            raise RuntimeError(
                f"No persisted corpus found at {path}. Run: "
                "python -m ibex_rag.main --docs-path ./docs/raw --reindex"
            )

        rows = json.loads(path.read_text(encoding="utf-8"))
        self.documents = []
        self.figure_source_documents = []
        self.figures = []
        self.chunks = [Chunk(**row) for row in rows]
        self.chunk_lookup = {chunk.chunk_id: chunk for chunk in self.chunks}

        # These are query-time indexes reconstructed from clean, persisted chunks.
        # They are cheap compared with ingestion/Docling and avoid raw corpus churn.
        self.bm25_index.build(self.chunks)
        self.splade_index.build(self.chunks)
        self.colbert_index.build(self.chunks)
        self.assembler = ContextAssembler(self.config, self.chunk_lookup)
        logger.info("Loaded %d retrieval chunks from %s", len(self.chunks), path)
        self._load_figure_chunks()

    def clear_index_state(self) -> None:
        """Clear retrieval-ready state owned by the pipeline before a full reindex."""
        cache_dir = self.config.storage.local_cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        for path in [
            self.config.storage.corpus_chunks_path,
            self.config.storage.figure_chunks_path,
            cache_dir / "chunk_manifest.json",
            self.config.storage.figure_manifest_path,
        ]:
            if path.exists():
                path.unlink()
        # Keep Docling export cache by default because it is an expensive parser cache.
        # If you need a completely cold rebuild, delete .ibex_cache/docling_exports manually.

    def _iter_source_paths(self, docs_path: Path):
        for loader_name in self.config.loaders.enabled_source_loaders:
            loader = self.loaders[loader_name]
            pattern = self.config.loaders.glob_patterns[loader_name]
            for path in docs_path.glob(pattern):
                if path.is_file() and loader.supports(path):
                    yield loader_name, path

    def ingest(self, docs_path: Path | None = None, *, clear_existing: bool = False) -> None:
        if clear_existing:
            self.clear_index_state()

        docs_root = docs_path or self.config.loaders.docs_path
        loaded_docs: List[Document] = []
        figure_docs: List[Document] = []
        loaded_paths: List[Path] = []

        for loader_name, path in self._iter_source_paths(docs_root):
            logger.info("Loading %s via %s", path, loader_name)
            document = self.loaders[loader_name].load(path)
            document.metadata["version"] = "ibex_rag_v1"
            document = build_document_metadata(document)

            ext = str(document.metadata.get("source_extension", path.suffix.lower())).lower()

            # Keep standalone image docs for figure extraction only, not for main text chunking
            if loader_name == "docling" and ext in IMAGE_ONLY_EXTENSIONS:
                figure_docs.append(document)
            else:
                loaded_docs.append(document)

            loaded_paths.append(path)

        self.documents = loaded_docs
        self.figure_source_documents = figure_docs

        self.chunks = annotate_chunks_with_entities(
            build_corpus_chunks(self.documents),
            self.surface_entities,
        )
        self.chunk_lookup = {chunk.chunk_id: chunk for chunk in self.chunks}

        self.bm25_index.build(self.chunks)
        self.splade_index.build(self.chunks)
        self.colbert_index.build(self.chunks)

        if self.vector_store.enabled():
            logger.info("Uploading dense chunk cache to Qdrant")
            self.vector_store.recreate_collection()
            self.vector_store.upsert_chunks(self.chunks)

        self.assembler = ContextAssembler(self.config, self.chunk_lookup)

        if self.config.storage.persist_chunk_manifest:
            manifest = self.config.storage.local_cache_dir / "chunk_manifest.json"
            manifest.write_text(
                json.dumps(
                    [
                        {
                            "chunk_id": chunk.chunk_id,
                            "source": normalize_path(chunk.source),
                            "doc_type": chunk.doc_type,
                            "content_type": chunk.content_type,
                            "section_path": chunk.section_path,
                        }
                        for chunk in self.chunks
                    ],
                    indent=2,
                ),
                encoding="utf-8",
            )

        self._save_corpus_chunks()

        if self.config.loaders.enable_figure_extraction:
            figure_input_docs = self.documents + self.figure_source_documents

            self.figures = textify_figures(
                extract_figures_from_documents(figure_input_docs)
            )

            write_figure_manifest(
                self.figures,
                self.config.storage.figure_manifest_path,
            )

            self.figure_chunks = annotate_chunks_with_entities(
                build_figure_chunks(self.figures),
                self.surface_entities,
            )

            self.figure_chunk_lookup = {
                chunk.chunk_id: chunk for chunk in self.figure_chunks
            }

            self.figure_bm25_index.build(self.figure_chunks)

            self._save_figure_chunks()
        else:
            self.figure_chunks = []
            self.figure_chunk_lookup = {}

        # uncomment if want to answer these questions:
        # how many files did we see?
        # how many did we actually load?
        # which extensions exist in the corpus?
        # which extensions are still ignored?
        ######
        # audit_path = self.config.storage.local_cache_dir / "ingestion_audit.json"
        # write_ingestion_audit(docs_root, loaded_paths, audit_path)
        # logger.info("Wrote ingestion audit to %s", audit_path)

    def _save_figure_chunks(self) -> None:
        path = self.config.storage.figure_chunks_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([asdict(chunk) for chunk in self.figure_chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Saved %d figure chunks to %s", len(self.figure_chunks), path)

    def _collect_relevant_visuals(self, hits):
        visuals = []
        seen = set()

        for hit in hits:
            chunk = hit.chunk
            if chunk.content_type != "figure_text":
                continue

            payload = chunk.structured_payload or {}
            figure_id = payload.get("figure_id") or chunk.metadata.get("figure_id")

            if not figure_id or figure_id in seen:
                continue

            seen.add(figure_id)

            visuals.append({
                "figure_id": figure_id,
                "source_document": payload.get("source_document_path") or chunk.metadata.get("source_document_path") or chunk.source,
                "section": " > ".join(chunk.section_path),
                "type": payload.get("diagram_type") or chunk.metadata.get("diagram_type"),
                "image_path": payload.get("image_path") or chunk.metadata.get("image_path"),
                "caption": payload.get("caption") or chunk.metadata.get("caption"),
                "reason": f"Retrieved by {hit.retriever} for the visual query.",
            })

        return visuals
    

    def _promote_source_text_for_figures(self, query: str, hits):
        q = query.lower()

        if not self._should_use_figures(query, None):
            return hits

        # For now, simple targeted promotion.
        # Later this should use FigureArtifact.linked_chunk_ids.
        for hit in hits:
            chunk = hit.chunk
            haystack = " ".join([
                chunk.source or "",
                chunk.file_name or "",
                " ".join(chunk.section_path or []),
                chunk.text or "",
            ]).lower()

            if "cv32e40p" in q and "pipeline" in q:
                if "pipeline.rst" in haystack and "pipeline details" in haystack:
                    hit.fusion_score += 0.25

        hits.sort(key=lambda h: h.fusion_score, reverse=True)
        return hits
    

    def _load_figure_chunks(self) -> None:
        path = self.config.storage.figure_chunks_path

        if not path.exists():
            self.figure_chunks = []
            self.figure_chunk_lookup = {}
            logger.info("No figure chunks found at %s", path)
            return

        rows = json.loads(path.read_text(encoding="utf-8"))
        self.figure_chunks = [Chunk(**row) for row in rows]
        self.figure_chunk_lookup = {chunk.chunk_id: chunk for chunk in self.figure_chunks}

        self.figure_bm25_index.build(self.figure_chunks)

        logger.info("Loaded %d figure chunks from %s", len(self.figure_chunks), path)

    def _collect_relevant_visuals_from_context(self, context):
        visuals = []
        seen = set()

        for item in context.items:
            if item.content_type != "figure_text":
                continue

            chunk = self.figure_chunk_lookup.get(item.chunk_id) or self.chunk_lookup.get(item.chunk_id)
            if chunk is None:
                continue

            payload = chunk.structured_payload or {}
            figure_id = payload.get("figure_id") or chunk.metadata.get("figure_id")

            if not figure_id or figure_id in seen:
                continue

            seen.add(figure_id)

            visuals.append({
                "figure_id": figure_id,
                "source_document": payload.get("source_document_path") or chunk.metadata.get("source_document_path") or chunk.source,
                "section": " > ".join(chunk.section_path),
                "type": payload.get("diagram_type") or chunk.metadata.get("diagram_type"),
                "image_path": payload.get("image_path") or chunk.metadata.get("image_path"),
                "caption": payload.get("caption") or chunk.metadata.get("caption"),
                "reason": "Included in the assembled context for this visual query.",
            })

        return visuals

    def ask(self, query: str):
        if self.assembler is None:
            raise RuntimeError("Pipeline not ingested. Call ingest() first.")
        analysis, route = self.router.route(query)
        result_sets = []
        if "bm25" in self.config.retrieval.enabled_retrievers:
            result_sets.append(self.bm25.retrieve(query, route, top_k=route.candidate_depth))
        if "splade" in self.config.retrieval.enabled_retrievers:
            result_sets.append(self.splade.retrieve(query, route, top_k=route.candidate_depth))
        fused = self.fusion.fuse(analysis, route, result_sets, top_k=self.config.retrieval.fusion_top_k)
        figure_hits = []

        if self._should_use_figures(query, route) and self.figure_chunks:
            figure_hits = self.figure_bm25.retrieve(
                query,
                route,
                top_k=self.config.retrieval.figure_top_k,
            )

            selected_figure_hits = []

            for rank, hit in enumerate(figure_hits, start=1):
                hit.retriever = "figure_bm25"
                hit.debug["modality"] = "figure"
                hit.debug["evidence_strength"] = "secondary"

                # Put figure scores on the same rough scale as fused text scores.
                # The best figure should be useful, but not automatically beat the best text evidence.
                hit.fusion_score = 0.39 - (rank * 0.01)

                selected_figure_hits.append(hit)

            fused = fused + selected_figure_hits[: self.config.retrieval.max_figure_context_items]
            fused.sort(key=lambda h: h.fusion_score, reverse=True)

        if route.use_colbert_reranking:
            text_fused = [hit for hit in fused if hit.chunk.content_type != "figure_text"]
            fig_fused = [hit for hit in fused if hit.chunk.content_type == "figure_text"]

            text_fused = self.reranker.rerank(
                query,
                text_fused,
                top_n=self.config.retrieval.rerank_top_n,
            )

            fused = text_fused + fig_fused
        fused = self._promote_source_text_for_figures(query, fused)
        context = self.assembler.assemble(query, analysis, route, fused)
        print("\n=== ASSEMBLED CONTEXT ITEMS ===")
        for i, item in enumerate(context.items, 1):
            print(f"[{i}] {item.file_name} :: {' > '.join(item.section_path)} :: {item.chunk_id}")
            print(item.text[:500])
            print("---")
        visuals = self._collect_relevant_visuals_from_context(context)
        answer = self.answerer.generate(query, context)
        return {
            "analysis": analysis,
            "route": route,
            "context": context,
            "answer": answer,
            "hits": fused,
            "visuals": visuals,
        }
    
    def _should_use_figures(self, query: str, route) -> bool:
        if not self.config.retrieval.enable_figure_retrieval:
            return False

        q = query.lower()

        visual_terms = [
            "figure",
            "diagram",
            "image",
            "shown",
            "drawing",
            "block diagram",
            "architecture",
            "pipeline",
            "datapath",
            "data path",
            "control path",
            "flow",
            "timing",
            "waveform",
            "state machine",
            "fsm",
            "handshake",
            "ready",
            "valid",
            "connect",
            "connection",
            "interconnect",
        ]

        return any(term in q for term in visual_terms)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ibex-first modular RAG pipeline")
    parser.add_argument("--docs-path", type=Path, default=None, help="Root path for source documents")
    parser.add_argument("--reindex", action="store_true", help="Force re-ingestion and re-indexing")
    parser.add_argument("--query", type=str, default=None, help="Single query to run after ingestion")
    parser.add_argument("--print-hits", action="store_true", help="Print retrieved hits and scores")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = load_config()
    pipeline = IbexRAGPipeline(config)

    if args.reindex:
        pipeline.ingest(args.docs_path, clear_existing=True)
        if not args.query:
            print("Reindex complete. Query mode will now reuse the persisted corpus/index state.")
            return
    elif args.query:
        pipeline.load_indexed_state()
    else:
        pipeline.load_indexed_state()

    if args.query:
        result = pipeline.ask(args.query)
        print("\n=== ROUTE ===")
        print(result["route"])
        print("\n=== ANSWER ===")
        print(result["answer"].answer_text)
        print("\n=== CITATIONS ===")
        for citation in result["answer"].citations:
            print(f"- {citation.file_name} :: {' > '.join(citation.section_path)} :: {citation.chunk_id}")
        if args.print_hits:
            print("\n=== HITS ===")
            for hit in result["hits"][:10]:
                print(
                    f"{hit.chunk.chunk_id} | {hit.retriever} | fusion={hit.fusion_score:.4f} | "
                    f"doc={hit.chunk.doc_type} | content={hit.chunk.content_type} | "
                    f"section={' > '.join(hit.chunk.section_path)}"
                )
        if result.get("visuals"):
            print("\n=== RELEVANT VISUALS ===")
            for idx, visual in enumerate(result["visuals"], 1):
                print(f"[Figure {idx}]")
                print(f"Figure ID: {visual['figure_id']}")
                print(f"Source: {visual['source_document']}")
                print(f"Section: {visual['section']}")
                print(f"Type: {visual['type']}")
                print(f"Image: {visual['image_path']}")
                print(f"Caption: {visual.get('caption') or 'not available'}")
                print(f"Reason: {visual['reason']}")
    else:
        while True:
            query = input("\nAsk something (or 'exit'): ").strip()
            if query.lower() == "exit":
                break
            result = pipeline.ask(query)
            print("\n=== ROUTE ===")
            print(result["route"])
            print("\n=== ANSWER ===")
            print(result["answer"].answer_text)


if __name__ == "__main__":
    main()
