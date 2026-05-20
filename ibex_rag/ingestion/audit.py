from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable


def write_ingestion_audit(
    root: Path,
    loaded_paths: Iterable[Path],
    output_path: Path,
) -> None:
    all_files = [p for p in root.rglob("*") if p.is_file()]
    loaded_paths = list(loaded_paths)

    ext_all = Counter((p.suffix.lower() or "<none>") for p in all_files)
    ext_loaded = Counter((p.suffix.lower() or "<none>") for p in loaded_paths)

    payload = {
        "root": str(root),
        "total_files": len(all_files),
        "loaded_files": len(loaded_paths),
        "extensions_seen": dict(sorted(ext_all.items())),
        "extensions_loaded": dict(sorted(ext_loaded.items())),
        "unloaded_extensions": {
            ext: count for ext, count in sorted(ext_all.items()) if ext_loaded.get(ext, 0) == 0
        },
        "sample_loaded": [str(p) for p in loaded_paths[:50]],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")