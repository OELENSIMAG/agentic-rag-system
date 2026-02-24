from core.embedding.embedding_interface import EmbeddingInterface
from voyageai.client import Client

class VoyageAIEmbedding(EmbeddingInterface):
    def __init__(self, api_key: str, model: str):
        self.client = Client(api_key=api_key)
        self.model = model
        self.embedding_dimension: int | None = None
    
    def embed(self, text: str) -> list:
        result = self.client.embed(texts=[text], model=self.model)
        embedding = result.embeddings[0]
        if self.embedding_dimension is None:
            self.embedding_dimension = len(embedding)
        return embedding
    
    def embed_batch(self, texts: list) -> list:
        result = self.client.embed(texts=texts, model=self.model)
        if self.embedding_dimension is None and result.embeddings:
            self.embedding_dimension = len(result.embeddings[0])
        return result.embeddings
    
    def get_embedding_dimension(self) -> int:
        if self.embedding_dimension is None:
            self.embed("dimension probe")
        return self.embedding_dimension  # type: ignore
    
    def get_model_info(self) -> dict:
        return {
            "model_name": self.model,
            "embedding_dimension": self.get_embedding_dimension()
        }