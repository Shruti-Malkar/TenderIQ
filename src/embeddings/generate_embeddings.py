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

    chunks = data.get(
        "chunks",
        []
    )

    if not chunks:

        raise ValueError(
            "No chunks found in chunks.json"
        )

    print()
    print("=" * 80)
    print("CHUNKS LOADED")
    print("=" * 80)

    print(
        "Total chunks:",
        len(chunks)
    )

    return chunks


# ============================================================
# LOAD BGE MODEL
# ============================================================

def load_model():

    print()
    print("=" * 80)
    print("LOADING EMBEDDING MODEL")
    print("=" * 80)

    print(
        "Model:",
        MODEL_NAME
    )

    print()
    print(
        "The model may download the first time."
    )

    model = SentenceTransformer(
        MODEL_NAME
    )

    print()
    print(
        "Model loaded successfully."
    )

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

    print(
        "Total texts:",
        len(texts)
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )

    print()

    embeddings = model.encode(

        texts,

        batch_size=BATCH_SIZE,

        show_progress_bar=True,

        convert_to_numpy=True,

        normalize_embeddings=True

    )

    print()
    print(
        "Embedding generation completed."
    )

    return embeddings


# ============================================================
# SAVE EMBEDDINGS
# ============================================================

def save_embeddings(embeddings):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    np.save(
        EMBEDDINGS_FILE,
        embeddings
    )

    print()
    print("=" * 80)
    print("EMBEDDINGS SAVED")
    print("=" * 80)

    print(
        "File:",
        EMBEDDINGS_FILE
    )

    print(
        "Shape:",
        embeddings.shape
    )

    print(
        "Data type:",
        embeddings.dtype
    )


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

            "page_start": chunk.get(
                "page_start"
            ),

            "page_end": chunk.get(
                "page_end"
            )

        })

    return mapping


# ============================================================
# SAVE CHUNK MAPPING
# ============================================================

def save_mapping(mapping):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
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
    print("CHUNK MAPPING SAVED")
    print("=" * 80)

    print(
        "File:",
        MAPPING_FILE
    )

    print(
        "Total mappings:",
        len(mapping)
    )


# ============================================================
# VALIDATE EMBEDDINGS
# ============================================================

def validate_embeddings(
    chunks,
    embeddings,
    mapping
):

    print()
    print("=" * 80)
    print("VALIDATING EMBEDDINGS")
    print("=" * 80)

    number_of_chunks = len(
        chunks
    )

    number_of_embeddings = len(
        embeddings
    )

    number_of_mappings = len(
        mapping
    )


    # --------------------------------------------------------
    # Check number of chunks
    # --------------------------------------------------------

    print(
        "Chunks:",
        number_of_chunks
    )

    print(
        "Embeddings:",
        number_of_embeddings
    )

    print(
        "Mappings:",
        number_of_mappings
    )


    if number_of_chunks != number_of_embeddings:

        raise ValueError(
            "ERROR: Number of chunks and embeddings do not match."
        )


    if number_of_chunks != number_of_mappings:

        raise ValueError(
            "ERROR: Number of chunks and mappings do not match."
        )


    # --------------------------------------------------------
    # Check embedding dimension
    # --------------------------------------------------------

    embedding_dimension = embeddings.shape[1]

    print(
        "Embedding dimension:",
        embedding_dimension
    )


    # BGE-small-en-v1.5 produces 384-dimensional vectors
    if embedding_dimension != 384:

        print(
            "WARNING: Expected 384 dimensions, "
            f"but received {embedding_dimension}."
        )

    else:

        print(
            "Embedding dimension is correct: 384"
        )


    # --------------------------------------------------------
    # Check vector index mapping
    # --------------------------------------------------------

    for index, item in enumerate(mapping):

        if item["vector_index"] != index:

            raise ValueError(
                "ERROR: Vector index mapping is incorrect."
            )


    print()
    print(
        "All embedding validations passed."
    )


# ============================================================
# SHOW SAMPLE
# ============================================================

def show_sample(
    chunks,
    embeddings
):

    print()
    print("=" * 80)
    print("SAMPLE EMBEDDING")
    print("=" * 80)

    first_chunk = chunks[0]

    first_embedding = embeddings[0]


    print(
        "Chunk ID:",
        first_chunk.get(
            "chunk_id"
        )
    )

    print(
        "Section:",
        first_chunk.get(
            "section_title"
        )
    )

    print(
        "Pages:",
        first_chunk.get(
            "page_start"
        ),
        "-",
        first_chunk.get(
            "page_end"
        )
    )

    print()

    print(
        "Embedding dimension:",
        len(first_embedding)
    )

    print()

    print(
        "First 10 values:"
    )

    print(
        first_embedding[:10]
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 80)
    print("TENDER DOCUMENT EMBEDDING PIPELINE")
    print("=" * 80)


    # --------------------------------------------------------
    # STEP 1: Load chunks
    # --------------------------------------------------------

    chunks = load_chunks()


    # --------------------------------------------------------
    # STEP 2: Prepare text
    # --------------------------------------------------------

    texts = prepare_texts(
        chunks
    )


    # --------------------------------------------------------
    # STEP 3: Load BGE model
    # --------------------------------------------------------

    model = load_model()


    # --------------------------------------------------------
    # STEP 4: Generate embeddings
    # --------------------------------------------------------

    embeddings = generate_embeddings(

        model,

        texts

    )


    # --------------------------------------------------------
    # STEP 5: Create chunk mapping
    # --------------------------------------------------------

    mapping = create_mapping(
        chunks
    )


    # --------------------------------------------------------
    # STEP 6: Validate
    # --------------------------------------------------------

    validate_embeddings(

        chunks,

        embeddings,

        mapping

    )


    # --------------------------------------------------------
    # STEP 7: Save embeddings
    # --------------------------------------------------------

    save_embeddings(
        embeddings
    )


    # --------------------------------------------------------
    # STEP 8: Save mapping
    # --------------------------------------------------------

    save_mapping(
        mapping
    )


    # --------------------------------------------------------
    # STEP 9: Show sample
    # --------------------------------------------------------

    show_sample(

        chunks,

        embeddings

    )


    # --------------------------------------------------------
    # COMPLETE
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("EMBEDDING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)

    print()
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

    print()
    print(
        "Output directory:",
        OUTPUT_DIR
    )

    print()
    print(
        "Next stage: FAISS indexing"
    )

    print("=" * 80)


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()