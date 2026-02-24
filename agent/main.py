"""
Entry point for the RAG Agent CLI.
Loads environment variables, initializes all components, and starts
an interactive conversation loop.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv

from agent.gemini_rag_agent import GeminiRAGAgent
from core.embedding.voyageai_engine import VoyageAIEmbedding
from core.vectordb.chromadb_engine import ChromaDBEngine

# ─── Config ───────────────────────────────────────────────────────
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "ingestion", "chroma_db")
COLLECTION_NAME = "big_tech_docs"


def main() -> None:
    # ─── Read env vars ────────────────────────────────────────────
    gemini_key = os.getenv("GEMINI_API_KEY")
    voyage_key = os.getenv("VOYAGE_API_KEY")
    embedding_model = os.getenv("EMBEDDING_MODEL")
    gemini_model = os.getenv("GEMINI_MODEL")

    if not all([gemini_key, voyage_key, embedding_model, gemini_model]):
        print("ERROR: GEMINI_API_KEY, VOYAGE_API_KEY, EMBEDDING_MODEL or GEMINI_MODEL missing in .env")
        sys.exit(1)

    # ─── Build components ─────────────────────────────────────────
    embedder = VoyageAIEmbedding(api_key=voyage_key, model=embedding_model)  # type: ignore[arg-type]
    vector_db = ChromaDBEngine(persist_path=CHROMA_PATH)

    if not vector_db.has_collection(COLLECTION_NAME):
        print(
            f"Collection '{COLLECTION_NAME}' not found. "
            "Run  python ingestion/ingest_docs.py  first."
        )
        sys.exit(1)

    # ─── Create agent ─────────────────────────────────────────────
    agent = GeminiRAGAgent(
        gemini_api_key=gemini_key,  # type: ignore[arg-type]
        embedder=embedder,
        vector_db=vector_db,
        collection_name=COLLECTION_NAME,
        model=gemini_model,  # type: ignore[arg-type]
    )

    # ─── Interactive loop ─────────────────────────────────────────
    print("=" * 60)
    print(f"  RAG AGENT — {gemini_model} + ChromaDB")
    print("  Type 'quit' to exit, 'reset' to clear memory.")
    print("=" * 60)
    print("\n  Example queries:")
    print("  • How much funding did OpenAI raise?")
    print("  • What is Anthropic's relationship with Amazon?")
    print("  • What happened with Meta and Scale AI?")
    print("  • Who is Sam Altman?")
    print("  • NVIDIA GPU market dominance")
    
    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("\nGoodbye!")
            break
        if user_input.lower() == "reset":
            agent.reset_memory()
            print("Memory cleared.")
            continue

        answer = agent.send_message(user_input)
        print(f"\nAgent: {answer}")


if __name__ == "__main__":
    main()
