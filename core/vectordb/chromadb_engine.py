import chromadb
from core.vectordb.vectordb_interface import VectorDBInterface


class ChromaDBEngine(VectorDBInterface):
    """
    ChromaDB implementation of VectorDBInterface.
    Supports both persistent (disk) and ephemeral (in-memory) modes.
    """

    def __init__(self, persist_path: str | None = None):
        """
        Args:
            persist_path: Path to store data on disk. If None, uses in-memory storage.
        """
        if persist_path:
            self._client = chromadb.PersistentClient(path=persist_path)
        else:
            self._client = chromadb.Client()

    def create_collection(self, name: str, **kwargs) -> None:
        """
        Create a new collection. If it already exists, does nothing.

        Args:
            name: Name of the collection.
            **kwargs: Passed to chromadb (e.g. metadata={"hnsw:space": "cosine"}).
        """
        self._client.get_or_create_collection(name=name, **kwargs)

    def drop_collection(self, name: str) -> None:
        """
        Delete a collection and all its data.

        Args:
            name: Name of the collection to delete.

        Raises:
            ValueError: If the collection does not exist.
        """
        self._client.delete_collection(name=name)

    def has_collection(self, name: str) -> bool:
        """
        Check whether a collection exists.

        Args:
            name: Name of the collection.

        Returns:
            True if the collection exists, False otherwise.
        """
        existing = [col.name for col in self._client.list_collections()]
        return name in existing

    def list_collections(self) -> list[str]:
        """
        List all existing collection names.

        Returns:
            List of collection name strings.
        """
        return [col.name for col in self._client.list_collections()]

    def insert(
        self,
        collection_name: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str] | None = None,
        metadatas: list[dict] | None = None,
    ) -> None:
        """
        Insert vectors into a collection (upsert — updates if ID already exists).

        Args:
            collection_name: Target collection (must exist).
            ids: Unique ID per entry.
            embeddings: Embedding vectors.
            documents: Optional raw text per entry.
            metadatas: Optional metadata dict per entry.
        """
        collection = self._client.get_collection(name=collection_name)

        params = {"ids": ids, "embeddings": embeddings}
        if documents is not None:
            params["documents"] = documents
        if metadatas is not None:
            params["metadatas"] = metadatas

        collection.upsert(**params)

    def search(
        self,
        collection_name: str,
        query_embeddings: list[list[float]],
        n_results: int = 5,
        where: dict | None = None,
    ) -> dict:
        """
        Search for the most similar vectors in a collection.

        Args:
            collection_name: Collection to search in.
            query_embeddings: One or more query vectors.
            n_results: Number of top results to return.
            where: Optional metadata filter (e.g. {"source": "doc1.md"}).

        Returns:
            Dict with keys: 'ids', 'documents', 'metadatas', 'distances'.
        """
        collection = self._client.get_collection(name=collection_name)

        params = {
            "query_embeddings": query_embeddings,
            "n_results": n_results,
        }
        if where is not None:
            params["where"] = where

        results = collection.query(**params)

        return {
            "ids": results["ids"],
            "documents": results.get("documents"),
            "metadatas": results.get("metadatas"),
            "distances": results.get("distances"),
        }
