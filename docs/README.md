# Documentation Corpus Folder

This folder is the source registry and local staging area for the Ibex-first hardware-documentation corpus.

## Goals

- keep a clean list of approved source documents and repositories
- separate **source registration** from **actual ingestion/parsing**
- make future expansion to HTML, PDF, register tables, diagrams, and multimodal artifacts straightforward
- keep Ibex as the primary focus while supporting broader hardware and EDA documentation

## Layout

- `source_registry.yaml` — canonical source list and metadata
- `fetch_sources.py` — bootstrap utility to clone repositories and optionally download files
- `raw/` — local checked-out repositories and downloaded artifacts
- `manifests/` — generated fetch manifests / metadata snapshots

## Suggested workflow

1. Add or edit sources in `source_registry.yaml`.
2. Run `python docs/fetch_sources.py --manifest docs/source_registry.yaml --root docs/raw`.
3. Point ingestion at the staged corpus under `docs/raw/`.
4. Normalize all parsed outputs into the shared `Document` / `Chunk` schema.

## Source categories currently registered

- Ibex / lowRISC
- OpenTitan
- RISC-V specifications
- AMBA / bus specifications
- MCU / vendor datasheets
- EDA programming guides
- PULP platform AXI documentation

## Notes

- Some vendor or standards pages may have licensing, access-control, or redistribution constraints.
- The registry keeps the URL and ingestion intent even when automatic downloading is not appropriate.
- PDF-heavy sources should be parsed through the PDF loader pipeline and enriched later with figures, tables, timing diagrams, and state-machine extraction.
