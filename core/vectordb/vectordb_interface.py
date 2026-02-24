from abc import ABC, abstractmethod


class VectorDBInterface(ABC):
    """Abstract interface for vector database engines."""

    @abstractmethod
    def create_collection(self, name: str, **kwargs) -> None:
        """
        Create a new collection.

        Args:
            name: Name of the collection to create.
            **kwargs: Additional engine-specific options (e.g. distance metric).
        """
        pass

    @abstractmethod
    def drop_collection(self, name: str) -> None:
        """
        Delete a collection and all its data.

        Args:
            name: Name of the collection to drop.
        """
        pass

    @abstractmethod
    def has_collection(self, name: str) -> bool:
        """
        Check whether a collection exists.

        Args:
            name: Name of the collection.

        Returns:
            True if the collection exists, False otherwise.
        """
        pass

    @abstractmethod
    def list_collections(self) -> list[str]:
        """
        List all existing collection names.

        Returns:
            List of collection names.
        """
        pass

    @abstractmethod
    def insert(
        self,
        collection_name: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str] | None = None,
        metadatas: list[dict] | None = None,
    ) -> None:
        """
        Insert vectors (and optional documents/metadata) into a collection.

        Args:
            collection_name: Target collection.
            ids: Unique ID for each entry.
            embeddings: List of embedding vectors.
            documents: Optional raw text for each entry.
            metadatas: Optional metadata dict for each entry.
        """
        pass

    @abstractmethod
    def search(
        self,
        collection_name: str,
        query_embeddings: list[list[float]],
        n_results: int = 5,
        where: dict | None = None,
    ) -> list[dict]:
        """
        Search for the most similar vectors in a collection.

        Args:
            collection_name: Collection to search in.
            query_embeddings: Query vector(s).
            n_results: Number of results to return.
            where: Optional metadata filter.

        Returns:
            List of result dicts with keys: 'ids', 'documents', 'metadatas', 'distances'.
        """
        pass
