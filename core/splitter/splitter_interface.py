from abc import ABC, abstractmethod

class SplitterInterface(ABC):
    """Abstract interface for text splitters."""

    @abstractmethod
    def split(self, text: str) -> list:
        """
        Split the input text into smaller chunks.
        
        Args:
            text: The input text to be split
            
        Returns:
            A list of text chunks
        """
        pass

    