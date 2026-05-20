from __future__ import annotations

import logging
from typing import Iterable, List, Optional

from ibex_rag.config import AppConfig
from ibex_rag.schemas import Chunk
from ibex_rag.utils import qdrant_point_id

logger = logging.getLogger(__name__)

try:  # pragma: no cover
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
except ImportError:  # pragma: no cover
    QdrantClient = None
    Distance = None
    PointStruct = None
    VectorParams = None

try:  # pragma: no cover
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None


class VectorStore:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.client = None
        self.model = None
        if QdrantClient is not None and config.storage.qdrant_url:
            self.client = QdrantClient(url=config.storage.qdrant_url, api_key=config.storage.qdrant_api_key)
        if SentenceTransformer is not None:
            try:
                self.model = SentenceTransformer(config.models.dense_embedding_model)
            except Exception as exc:
                logger.warning("Dense embedding model unavailable: %s", exc)

    def enabled(self) -> bool:
        return self.client is not None and self.model is not None

    def recreate_collection(self) -> None:
        if not self.enabled() or VectorParams is None or Distance is None:
            return
        collection = self.config.storage.qdrant_dense_collection
        if self.client.collection_exists(collection):
            self.client.delete_collection(collection)
        self.client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=self.model.get_sentence_embedding_dimension(), distance=Distance.COSINE),
        )

    def upsert_chunks(self, chunks: Iterable[Chunk]) -> None:
        if not self.enabled() or PointStruct is None:
            return
        chunk_list = list(chunks)
        vectors = self.model.encode([chunk.text for chunk in chunk_list], normalize_embeddings=True)
        points = []
        for chunk, vector in zip(chunk_list, vectors):
            points.append(
                PointStruct(
                    id=qdrant_point_id(chunk.chunk_id),
                    vector=vector.tolist(),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "source": chunk.source,
                        "file_name": chunk.file_name,
                        "doc_type": chunk.doc_type,
                        "content_type": chunk.content_type,
                        "component_scope": chunk.component_scope,
                        "section_title": chunk.section_title,
                        "section_path": " > ".join(chunk.section_path),
                    },
                )
            )
        self.client.upload_points(collection_name=self.config.storage.qdrant_dense_collection, points=points, wait=True)
