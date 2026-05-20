from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, List

from ibex_rag.schemas import Document


class BaseDocumentLoader(ABC):
    source_type: str

    @abstractmethod
    def supports(self, path: Path) -> bool:
        raise NotImplementedError

    @abstractmethod
    def load(self, path: Path) -> Document:
        raise NotImplementedError

    def load_many(self, paths: Iterable[Path]) -> List[Document]:
        return [self.load(path) for path in paths if self.supports(path)]
