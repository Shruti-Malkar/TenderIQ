import json
import os

import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/chunks/chunks.json"

OUTPUT_DIR = "data/processed/embeddings"

EMBEDDINGS_FILE = os.path.join(
    OUTPUT_DIR,
    "embeddings.npy"
)

MAPPING_FILE = os.path.join(
    OUTPUT_DIR,
    "chunk_mapping.json"
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"

BATCH_SIZE = 16


# ============================================================
# LOAD CHUNKS
# ============================================================

def load_chunks():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Chunks file not found:\n{INPUT_FILE}"
        )

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    chunks = data.get("chunks", [])

    if not chunks:
        raise ValueError(
            "No chunks found in chunks.json"
        )

    print("=" * 80)
    print("CHUNKS LOADED")
    print("=" * 80)

    print("Total chunks:", len(chunks))

    return chunks


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print()
    print("=" * 80)
    print("LOADING EMBEDDING MODEL")
    print("=" * 80)

    print("Model:", MODEL_NAME)

    model = SentenceTransformer(
        MODEL_NAME
    )

    print("Model loaded successfully.")

    return model


# ============================================================
# PREPARE TEXT
# ============================================================

def prepare_texts(chunks):

    texts = []

    for chunk in chunks:

        text = chunk.get(
            "text",
            ""
        ).strip()

        if not text:
            text = " "

        texts.append(text)

    return texts


# ============================================================
# GENERATE EMBEDDINGS
# ============================================================

def generate_embeddings(
    model,
    texts
):

    print()
    print("=" * 80)
    print("GENERATING EMBEDDINGS")
    print("=" * 80)

    print("Total texts:", len(texts))
    print("Batch size:", BATCH_SIZE)

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print()
    print("Embedding generation completed.")

    return embeddings


# ============================================================
# CREATE CHUNK MAPPING
# ============================================================

def create_mapping(chunks):

    mapping = []

    for index, chunk in enumerate(chunks):

        mapping.append({

            "vector_index": index,

            "chunk_id": chunk.get(
                "chunk_id"
            ),

            "tender_id": chunk.get(
                "tender_id"
            ),

            "bid_number": chunk.get(
                "bid_number"
            ),

            "section_id": chunk.get(
                "section_id"
            ),

            "section_title": chunk.get(
                "section_title"
            ),

            # IMPORTANT:
            # Preserve subsection metadata
            "subsection_id": chunk.get(
                "subsection_id"
            ),

            "subsection_title": chunk.get(
                "subsection_title"
            ),

            "page_start": chunk.get(
                "page_start"
            ),

            "page_end": chunk.get(
                "page_end"
            )
        })

    return mapping


# ============================================================
# VALIDATE
# ============================================================

def validate(
    chunks,
    embeddings,
    mapping
):

    print()
    print("=" * 80)
    print("VALIDATING EMBEDDINGS")
    print("=" * 80)

    chunk_count = len(chunks)
    embedding_count = len(embeddings)
    mapping_count = len(mapping)

    print("Chunks:", chunk_count)
    print("Embeddings:", embedding_count)
    print("Mappings:", mapping_count)

    # --------------------------------------------------------
    # Count must match
    # --------------------------------------------------------

    if chunk_count != embedding_count:

        raise ValueError(
            "Chunks and embeddings count do not match."
        )

    if chunk_count != mapping_count:

        raise ValueError(
            "Chunks and mappings count do not match."
        )

    # --------------------------------------------------------
    # Dimension
    # --------------------------------------------------------

    if embeddings.ndim != 2:

        raise ValueError(
            "Embeddings are not a 2D array."
        )

    dimension = embeddings.shape[1]

    print(
        "Embedding dimension:",
        dimension
    )

    if dimension != 384:

        raise ValueError(
            f"Expected 384 dimensions, got {dimension}"
        )

    print(
        "Embedding dimension is correct: 384"
    )

    # --------------------------------------------------------
    # Check vector indexes
    # --------------------------------------------------------

    for index, item in enumerate(mapping):

        if item["vector_index"] != index:

            raise ValueError(
                f"Incorrect vector index at {index}"
            )

    # --------------------------------------------------------
    # Check chunk order
    # --------------------------------------------------------

    chunk_ids = [
        chunk.get("chunk_id")
        for chunk in chunks
    ]

    mapping_ids = [
        item.get("chunk_id")
        for item in mapping
    ]

    if chunk_ids != mapping_ids:

        raise ValueError(
            "Chunk order does not match mapping order."
        )

    # --------------------------------------------------------
    # Check subsection information
    # --------------------------------------------------------

    chunks_with_subsection = 0
    chunks_without_subsection = 0

    for chunk in chunks:

        subsection_id = chunk.get(
            "subsection_id"
        )

        subsection_title = chunk.get(
            "subsection_title"
        )

        if subsection_id:

            chunks_with_subsection += 1

            if not subsection_title:

                raise ValueError(
                    "Chunk has subsection_id "
                    "but no subsection_title."
                )

        else:

            chunks_without_subsection += 1

    print(
        "Chunks with subsection:",
        chunks_with_subsection
    )

    print(
        "Chunks without subsection:",
        chunks_without_subsection
    )

    print()
    print(
        "All embedding validations passed."
    )


# ============================================================
# SAVE
# ============================================================

def save_outputs(
    embeddings,
    mapping
):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    np.save(
        EMBEDDINGS_FILE,
        embeddings
    )

    with open(
        MAPPING_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            mapping,
            file,
            indent=2,
            ensure_ascii=False
        )

    print()
    print("=" * 80)
    print("OUTPUTS SAVED")
    print("=" * 80)

    print(
        "Embeddings:",
        EMBEDDINGS_FILE
    )

    print(
        "Shape:",
        embeddings.shape
    )

    print(
        "Mapping:",
        MAPPING_FILE
    )

    print(
        "Mappings:",
        len(mapping)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 80)
    print("TENDER DOCUMENT EMBEDDING PIPELINE")
    print("=" * 80)

    # 1. Load latest chunks
    chunks = load_chunks()

    # 2. Prepare chunk text
    texts = prepare_texts(
        chunks
    )

    # 3. Load model
    model = load_model()

    # 4. Generate NEW embeddings
    embeddings = generate_embeddings(
        model,
        texts
    )

    # 5. Create NEW mapping
    mapping = create_mapping(
        chunks
    )

    # 6. Validate everything
    validate(
        chunks,
        embeddings,
        mapping
    )

    # 7. Save NEW embeddings + mapping
    save_outputs(
        embeddings,
        mapping
    )

    print()
    print("=" * 80)
    print("EMBEDDING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)

    print(
        "Chunks processed:",
        len(chunks)
    )

    print(
        "Embeddings generated:",
        len(embeddings)
    )

    print(
        "Embedding dimension:",
        embeddings.shape[1]
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()