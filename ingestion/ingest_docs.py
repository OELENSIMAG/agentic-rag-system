"""
Ingestion pipeline: lit les fichiers Markdown de big_tech_docs/,
les split par headers, génère les embeddings via VoyageAI,
et stocke tout dans une base ChromaDB persistante.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv

from core.splitter.markdown_splitter_engine import MarkdownSplitterEngine
from core.embedding.voyageai_engine import VoyageAIEmbedding
from core.vectordb.chromadb_engine import ChromaDBEngine

# ─── Config ───────────────────────────────────────────────────────
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "big_tech_docs")
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "big_tech_docs"
BATCH_SIZE = 20  # nombre de chunks à embedder par batch (limite API)


def run_ingestion():
    # ─── 1. Init des composants ───────────────────────────────────
    api_key = os.getenv("VOYAGE_API_KEY")
    if not api_key:
        raise ValueError("VOYAGE_API_KEY manquante dans .env")
    
    VOYAGE_MODEL = os.getenv("EMBEDDING_MODEL") 
    if not VOYAGE_MODEL:
        raise ValueError("EMBEDDING_MODEL manquant dans .env")
    
    splitter = MarkdownSplitterEngine()
    embedder = VoyageAIEmbedding(api_key=api_key, model=VOYAGE_MODEL)
    db = ChromaDBEngine(persist_path=CHROMA_PATH)

    # Créer ou récupérer la collection
    db.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    # ─── 2. Lire et splitter tous les .md ─────────────────────────
    md_files = sorted([f for f in os.listdir(DOCS_DIR) if f.endswith(".md")])
    print(f"Fichiers trouvés : {len(md_files)}\n")

    all_ids = []
    all_contents = []
    all_metadatas = []

    for filename in md_files:
        filepath = os.path.join(DOCS_DIR, filename)
        chunks = splitter.split_file(filepath)

        for i, chunk in enumerate(chunks):
            chunk_id = f"{filename}::chunk_{i}"
            metadata = {"source": filename}
            # Ajouter les metadata du splitter (Header 1, Header 2, etc.)
            metadata.update(chunk["metadata"])

            all_ids.append(chunk_id)
            all_contents.append(chunk["content"])
            all_metadatas.append(metadata)

        print(f"  {filename} → {len(chunks)} chunk(s)")

    print(f"\nTotal : {len(all_contents)} chunks à embedder")

    # ─── 3. Générer les embeddings par batch ──────────────────────
    all_embeddings = []
    total_batches = (len(all_contents) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(total_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(all_contents))
        batch_texts = all_contents[start:end]

        print(f"  Embedding batch {batch_idx + 1}/{total_batches} ({len(batch_texts)} chunks)...")
        embeddings = embedder.embed_batch(batch_texts)
        all_embeddings.extend(embeddings)

    print(f"Embeddings générés : {len(all_embeddings)} vecteurs de dimension {len(all_embeddings[0])}")

    # ─── 4. Insérer dans ChromaDB ─────────────────────────────────
    # Insérer par batch pour éviter les limites
    for batch_idx in range(total_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(all_contents))

        db.insert(
            collection_name=COLLECTION_NAME,
            ids=all_ids[start:end],
            embeddings=all_embeddings[start:end],
            documents=all_contents[start:end],
            metadatas=all_metadatas[start:end],
        )

    print(f"\nIngestion terminée : {len(all_ids)} chunks insérés dans ChromaDB ({CHROMA_PATH})")
    print(f"Collection : {COLLECTION_NAME}")


if __name__ == "__main__":
    run_ingestion()
