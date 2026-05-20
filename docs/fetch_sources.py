from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse
from urllib.request import urlretrieve

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyYAML is required to run fetch_sources.py") from exc

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("docs.fetch")


def load_manifest(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_name(url: str) -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name or "downloaded_file"
    return name


def clone_repo(url: str, target_dir: Path) -> Dict[str, Any]:
    if target_dir.exists() and any(target_dir.iterdir()):
        logger.info("Repo already present: %s", target_dir)
        return {"status": "exists", "path": str(target_dir)}
    cmd = ["git", "clone", "--depth", "1", url, str(target_dir)]
    logger.info("Cloning %s -> %s", url, target_dir)
    subprocess.run(cmd, check=True)
    return {"status": "cloned", "path": str(target_dir)}


def download_file(url: str, target_path: Path) -> Dict[str, Any]:
    if target_path.exists():
        logger.info("File already present: %s", target_path)
        return {"status": "exists", "path": str(target_path)}
    ensure_dir(target_path.parent)
    logger.info("Downloading %s -> %s", url, target_path)
    urlretrieve(url, target_path)
    return {"status": "downloaded", "path": str(target_path)}


def process_source(source: Dict[str, Any], root: Path, allow_downloads: bool) -> Dict[str, Any]:
    source_type = source["source_type"]
    local_dir = root / source["local_dir"]
    result: Dict[str, Any] = {
        "id": source["id"],
        "title": source["title"],
        "source_type": source_type,
        "url": source["url"],
        "category": source.get("category"),
        "status": "skipped",
    }

    try:
        if source_type == "git":
            result.update(clone_repo(source["url"], local_dir))
        elif source_type in {"pdf", "file"}:
            if allow_downloads:
                result.update(download_file(source["url"], local_dir))
            else:
                result["status"] = "reference_only"
                result["path"] = str(local_dir)
        else:
            result["status"] = "reference_only"
            result["path"] = str(local_dir)
    except Exception as exc:  # pragma: no cover
        result["status"] = "error"
        result["error"] = str(exc)

    return result


def write_snapshot(results: List[Dict[str, Any]], manifest_path: Path) -> Path:
    out_dir = manifest_path.parent / "manifests"
    ensure_dir(out_dir)
    snapshot_path = out_dir / "fetch_snapshot.json"
    with snapshot_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return snapshot_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch or register hardware documentation sources")
    parser.add_argument("--manifest", type=Path, default=Path("docs/source_registry.yaml"))
    parser.add_argument("--root", type=Path, default=Path("docs/raw"))
    parser.add_argument("--allow-downloads", action="store_true", help="Download PDF/file assets")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    ensure_dir(args.root)

    results = [process_source(source, args.root, args.allow_downloads) for source in manifest.get("sources", [])]
    snapshot = write_snapshot(results, args.manifest)
    logger.info("Wrote fetch snapshot to %s", snapshot)


if __name__ == "__main__":
    main()
