# Ibex RAG refactor

This refactor turns the original one-file prototype into a modular Ibex-first RAG package with:

- query understanding and metadata-driven routing
- BM25 + SPLADE first-stage retrieval
- RRF fusion with hardware-aware bonuses
- optional ColBERT-style reranking
- smarter context assembly
- grounded answer generation
- evaluation hooks

## Layout

- `ibex_rag/config.py`
- `ibex_rag/schemas.py`
- `ibex_rag/ingestion/`
- `ibex_rag/processing/`
- `ibex_rag/indexing/`
- `ibex_rag/routing/`
- `ibex_rag/retrieval/`
- `ibex_rag/assembly/`
- `ibex_rag/generation/`
- `ibex_rag/evaluation/`
- `ibex_rag/main.py`

## Quick start

```bash
python -m ibex_rag.main --docs-path ./opentitan --query "Which CSR controls Ibex interrupts?" --print-hits
```

## Environment

Set these only if you want model-backed routing/generation or dense caching:

- `OPENAI_API_KEY`
- `QDRANT_URL`
- `QDRANT_API_KEY`
- `IBEX_ENABLE_SMALL_LLM_ROUTER=1`
- `IBEX_ENABLE_FINAL_LLM=1`
- `IBEX_ENABLE_COLBERT=1`
- `IBEX_ENABLE_SPLADE_HF=1`

Without them, the package still runs using deterministic fallbacks with the same interfaces.


## Documentation corpus folder

The project now includes a top-level `docs/` folder for source registration and corpus staging:

- `docs/source_registry.yaml` — curated source list
- `docs/fetch_sources.py` — clone/download helper
- `docs/raw/` — local staged sources
- `docs/manifests/` — fetch snapshots

Example:

```bash
python docs/fetch_sources.py --manifest docs/source_registry.yaml --root docs/raw
python docs/fetch_sources.py --manifest docs/source_registry.yaml --root docs/raw --allow-downloads
```
