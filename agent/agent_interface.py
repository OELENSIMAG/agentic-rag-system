from abc import ABC, abstractmethod
from typing import Any


class AgentInterface(ABC):
    """Abstract interface for a conversational RAG agent."""

    @abstractmethod
    def search_knowledge_base(self, query: str) -> str:
        """
        Search the vector database for relevant chunks.

        Args:
            query: Natural language search query.

        Returns:
            Formatted string of the most relevant results.
        """
        pass

    @abstractmethod
    def send_message(self, user_input: str) -> str:
        """
        Send a user message to the agent and get a response.
        Handles the full tool-calling loop internally:
        appends the message to memory, calls the LLM, executes any
        requested tools, and returns the final assistant answer.

        Args:
            user_input: The user's message.

        Returns:
            The assistant's final text response.
        """
        pass

    @abstractmethod
    def reset_memory(self) -> None:
        """Clear the conversational memory."""
        pass

    @abstractmethod
    def get_memory(self) -> list[Any]:
        """
        Return the current conversation history.

        Returns:
            List of message objects stored in memory.
        """
        pass
