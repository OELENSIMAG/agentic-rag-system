from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from agent.agent_interface import AgentInterface
from core.embedding.embedding_interface import EmbeddingInterface
from core.vectordb.vectordb_interface import VectorDBInterface


# ─── Default search tool declaration for Gemini ──────────────────
_SEARCH_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_knowledge_base",
            description=(
                "Search the knowledge base for the most relevant chunks about "
                "big-tech companies and AI. Use this function to find factual "
                "information before answering."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "query": types.Schema(
                        type="STRING",
                        description=(
                            "The search query in natural language, preferably "
                            "in English for better results."
                        ),
                    ),
                },
                required=["query"],
            ),
        )
    ]
)

_DEFAULT_SYSTEM_PROMPT = (
    "You are an expert assistant in tech news and artificial intelligence.\n"
    "You have access to a search tool over a knowledge base containing articles "
    "about major tech companies (OpenAI, Google, Meta, Anthropic, NVIDIA, "
    "Microsoft, etc.).\n\n"
    "Rules:\n"
    "1. ALWAYS use the search_knowledge_base tool before answering a factual question.\n"
    "2. Base your answer ONLY on the retrieved documents. Do not make up information.\n"
    "3. Do NOT cite sources inline in your answer text.\n"
    "4. After your answer, add a blank line and then list all sources on a separate line "
    "using this exact format:  Sources: file1.md, file2.md\n"
    "5. If no relevant document is found, state it clearly.\n"
    "6. Answer in English.\n"
)


class GeminiRAGAgent(AgentInterface):
    """
    Concrete RAG agent powered by Gemini, a VoyageAI-compatible embedder,
    and a ChromaDB-compatible vector store.
    """

    def __init__(
        self,
        gemini_api_key: str,
        embedder: EmbeddingInterface,
        vector_db: VectorDBInterface,
        collection_name: str,
        *,
        model: str = "gemini-2.5-flash",
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
        n_results: int = 5,
    ) -> None:
        """
        Initialize the RAG agent.

        Args:
            gemini_api_key: API key for the Gemini model.
            embedder: Embedding engine (must implement EmbeddingInterface).
            vector_db: Vector database engine (must implement VectorDBInterface).
            collection_name: Name of the collection to search.
            model: Gemini model identifier.
            system_prompt: System-level instructions for the agent.
            n_results: Number of top results to retrieve per search.
        """
        self._client = genai.Client(api_key=gemini_api_key)
        self._embedder = embedder
        self._vector_db = vector_db
        self._collection_name = collection_name
        self._model = model
        self._system_prompt = system_prompt
        self._n_results = n_results
        self._memory: list[Any] = []

    # ─── Knowledge-base search ────────────────────────────────────

    def search_knowledge_base(self, query: str) -> str:
        """Embed the query, search ChromaDB, and return formatted results."""
        query_embedding = self._embedder.embed(query)

        results = self._vector_db.search(
            collection_name=self._collection_name,
            query_embeddings=[query_embedding],
            n_results=self._n_results,
        )

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        if not documents:
            return "No relevant documents found."

        formatted: list[str] = []
        for i, (doc_id, doc, meta, dist) in enumerate(
            zip(ids, documents, metadatas, distances)
        ):
            source = meta.get("source", "?")
            headers = " > ".join(
                v for k, v in sorted(meta.items()) if k.startswith("Header")
            )
            formatted.append(
                f"[Result {i + 1}] (source: {source}, section: {headers}, "
                f"distance: {dist:.4f})\n{doc}"
            )

        return "\n\n---\n\n".join(formatted)

    # ─── Conversation ─────────────────────────────────────────────

    def send_message(self, user_input: str) -> str:
        """
        Send a user message, handle any tool calls, and return the
        assistant's final text response.
        """
        # Append user message to memory
        self._memory.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_input)],
            )
        )

        # Initial LLM call
        response = self._call_llm()

        # Tool-calling loop
        while response.candidates[0].content.parts:
            function_call = self._extract_function_call(response)
            if function_call is None:
                break  # No tool call → final answer ready

            # Execute the tool
            tool_args = dict(function_call.args)
            query = tool_args.get("query", "")
            tool_result = self.search_knowledge_base(query)

            # Append the assistant's tool-call turn and the tool result
            self._memory.append(response.candidates[0].content)
            self._memory.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=function_call.name,
                            response={"result": tool_result},
                        )
                    ],
                )
            )

            # Re-call LLM with the tool result
            response = self._call_llm()

        # Store and return the final answer
        assistant_text: str = response.text or ""
        self._memory.append(response.candidates[0].content)
        return assistant_text

    # ─── Memory management ────────────────────────────────────────

    def reset_memory(self) -> None:
        """Clear the conversation history."""
        self._memory.clear()

    def get_memory(self) -> list[Any]:
        """Return a copy of the current conversation memory."""
        return list(self._memory)

    # ─── Private helpers ──────────────────────────────────────────

    def _call_llm(self) -> Any:
        """Make a single Gemini generate_content call with the current memory."""
        return self._client.models.generate_content(
            model=self._model,
            contents=self._memory,
            config=types.GenerateContentConfig(
                system_instruction=self._system_prompt,
                tools=[_SEARCH_TOOL],
            ),
        )

    @staticmethod
    def _extract_function_call(response: Any) -> Any:
        """Return the first FunctionCall part in a response, or None."""
        for part in response.candidates[0].content.parts:
            if part.function_call:
                return part.function_call
        return None
