class FigureRetriever:
    def __init__(self, config: AppConfig, index: FieldAwareBM25Index) -> None:
        self.config = config
        self.index = index

    def retrieve(self, query: str, top_k: int):
        ...