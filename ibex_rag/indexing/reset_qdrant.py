from __future__ import annotations

from ibex_rag.config import load_config

try:
    from qdrant_client import QdrantClient
except ImportError:
    raise SystemExit("qdrant-client is not installed")


def main() -> None:
    config = load_config()

    if not config.storage.qdrant_url:
        raise SystemExit("QDRANT_URL is not configured")

    client = QdrantClient(
        url=config.storage.qdrant_url,
        api_key=config.storage.qdrant_api_key,
    )

    for collection in [
        config.storage.qdrant_collection,
        config.storage.qdrant_dense_collection,
    ]:
        if client.collection_exists(collection):
            print(f"Deleting collection: {collection}")
            client.delete_collection(collection)
        else:
            print(f"Collection not found: {collection}")

    print("Qdrant reset complete.")


if __name__ == "__main__":
    main()