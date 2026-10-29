import json
from pathlib import Path

import numpy as np

from src.vector_store.chroma_store import (
    get_chroma_collection,
    CHROMA_PATH,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks"
    / "chunks.json"
)

MAPPING_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "embeddings"
    / "chunk_mapping.json"
)

EMBEDDINGS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "embeddings"
    / "embeddings.npy"
)

BATCH_SIZE = 100
EXPECTED_DIMENSION = 768


def load_chunks():
    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        chunks = data.get("chunks", [])
    else:
        chunks = data

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("No valid chunks found.")

    return chunks


def load_mapping():
    with MAPPING_PATH.open("r", encoding="utf-8") as file:
        mapping = json.load(file)

    if not isinstance(mapping, list):
        raise ValueError("chunk_mapping.json must contain a list.")

    return mapping


def make_metadata(chunk, vector_index):
    metadata = {
        "vector_index": vector_index,
    }

    fields = [
        "tender_id",
        "bid_number",
        "section_id",
        "section_title",
        "subsection_id",
        "subsection_title",
        "page_start",
        "page_end",
        "word_count",
    ]

    for field in fields:
        value = chunk.get(field)

        if value is None:
            continue

        if isinstance(value, (str, int, float, bool)):
            metadata[field] = value

    return metadata


def main():
    print("Loading existing source data...")

    chunks = load_chunks()
    mapping = load_mapping()

    embeddings = np.load(
        EMBEDDINGS_PATH,
        allow_pickle=False,
    ).astype(np.float32, copy=False)

    # Validate embedding shape and values.
    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected a 2D array, got {embeddings.shape}"
        )

    if embeddings.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION} dimensions, "
            f"got {embeddings.shape[1]}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numeric values.")

    # Ensure all three source files are aligned.
    if not len(chunks) == len(mapping) == len(embeddings):
        raise ValueError(
            f"Count mismatch: chunks={len(chunks)}, "
            f"mapping={len(mapping)}, "
            f"embeddings={len(embeddings)}"
        )

    ids = []
    documents = []
    metadatas = []

    for index, (chunk, mapping_item) in enumerate(
        zip(chunks, mapping)
    ):
        chunk_id = chunk.get("chunk_id")

        if not chunk_id or not isinstance(chunk_id, str):
            raise ValueError(f"Invalid chunk ID at position {index}.")

        if mapping_item.get("vector_index") != index:
            raise ValueError(
                f"Invalid mapping vector_index at position {index}."
            )

        if mapping_item.get("chunk_id") != chunk_id:
            raise ValueError(
                f"Chunk/mapping ID mismatch at position {index}."
            )

        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing text for chunk {chunk_id}.")

        ids.append(chunk_id)
        documents.append(text)
        metadatas.append(make_metadata(chunk, index))

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs found.")

    collection = get_chroma_collection()

    # Refuse to overwrite existing records with this initial migration.
    if collection.count() != 0:
        raise RuntimeError(
            f"Collection already contains {collection.count()} records. "
            "Migration stopped to avoid overwriting existing data."
        )

    print("Source chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("ChromaDB path:", CHROMA_PATH)
    print("Collection:", collection.name)

    for start in range(0, len(ids), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(ids))

        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end].tolist(),
        )

        print(f"Inserted {end}/{len(ids)} records")

    # Verify persistence and retrieve a sample.
    final_count = collection.count()

    if final_count != len(chunks):
        raise RuntimeError(
            f"Expected {len(chunks)} records, got {final_count}."
        )

    sample = collection.get(
        ids=[ids[0]],
        include=["documents", "metadatas", "embeddings"],
    )

    if len(sample["ids"]) != 1:
        raise RuntimeError("Sample record verification failed.")

    print("\nMigration successful!")
    print("Collection:", collection.name)
    print("Records:", final_count)
    print(
        "Embedding dimensions:",
        len(sample["embeddings"][0]),
    )
    print("Sample ID:", sample["ids"][0])
    print("Sample metadata:", sample["metadatas"][0])


if __name__ == "__main__":
    main()