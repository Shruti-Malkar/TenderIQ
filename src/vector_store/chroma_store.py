from pathlib import Path

import chromadb


# Project root: tender-document-qa/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Persistent local database directory
CHROMA_PATH = PROJECT_ROOT / "data" / "vector_db" / "chroma"

# Collection containing tender document chunks
COLLECTION_NAME = "tender_chunks"


def get_chroma_collection():
    """Return the persistent ChromaDB collection."""

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    return collection