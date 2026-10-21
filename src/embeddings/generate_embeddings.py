from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import requests

from dotenv import load_dotenv


# ============================================================
# PATH SETUP
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Load environment variables from the project-root .env file.
load_dotenv(PROJECT_ROOT / ".env")


# ============================================================
# PATHS
# ============================================================

CHUNKS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks"
    / "chunks.json"
)

EMBEDDINGS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "embeddings"
)

EMBEDDINGS_FILE = (
    EMBEDDINGS_DIR
    / "embeddings.npy"
)

MAPPING_FILE = (
    EMBEDDINGS_DIR
    / "chunk_mapping.json"
)

# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Generate embeddings for tender chunks."
)

parser.add_argument(
    "--chunks",
    default=str(CHUNKS_FILE),
    help="Path to chunks.json"
)

parser.add_argument(
    "--embeddings-output",
    default=str(EMBEDDINGS_FILE),
    help="Path where embeddings.npy will be saved"
)

parser.add_argument(
    "--mapping-output",
    default=str(MAPPING_FILE),
    help="Path where chunk_mapping.json will be saved"
)

args = parser.parse_args()

CHUNKS_FILE = Path(args.chunks).resolve()
EMBEDDINGS_FILE = Path(args.embeddings_output).resolve()
MAPPING_FILE = Path(args.mapping_output).resolve()

EMBEDDINGS_DIR = EMBEDDINGS_FILE.parent

# ============================================================
# HOSTED EMBEDDING API
# ============================================================

# Jina's hosted API. Its vectors are 768-dimensional, unlike BGE-small's
# 384-dimensional vectors. Query-time embeddings MUST use this same model.
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "jina-embeddings-v2-base-en")
API_URL = "https://api.jina.ai/v1/embeddings"
API_KEY_ENV = "JINA_API_KEY"


# ============================================================
# EMBEDDING CONFIG
# ============================================================

BATCH_SIZE = 16  # conservative API request batch size

NORMALIZE_EMBEDDINGS = True

SHOW_PROGRESS = True


# ============================================================
# HINDI CHECK
# ============================================================

DEVANAGARI_RANGES = (
    (0x0900, 0x097F),
    (0xA8E0, 0xA8FF),
)


def contains_hindi(text: str) -> bool:
    if not text:
        return False

    for char in text:
        code = ord(char)

        for start, end in DEVANAGARI_RANGES:

            if start <= code <= end:
                return True

    return False


# ============================================================
# JSON LOADING
# ============================================================

def load_chunks() -> List[Dict[str, Any]]:
    logger.info("Loading tender chunks from %s", CHUNKS_FILE)

    if not CHUNKS_FILE.exists():
        logger.error("Chunks file not found: %s", CHUNKS_FILE)

        raise FileNotFoundError(
            f"chunks.json not found:\n"
            f"{CHUNKS_FILE}"
        )

    with CHUNKS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    if isinstance(data, dict):

        chunks = data.get(
            "chunks"
        )

    elif isinstance(data, list):

        chunks = data

    else:

        raise ValueError(
            "Invalid chunks.json format."
        )

    if not isinstance(
        chunks,
        list,
    ):

        raise ValueError(
            "chunks.json does not contain "
            "a valid 'chunks' list."
        )

    logger.info("Loaded %d chunks from %s", len(chunks), CHUNKS_FILE)
    return chunks


# ============================================================
# VALIDATE CHUNKS
# ============================================================

def validate_chunks(
    chunks: List[Dict[str, Any]]
) -> None:
    logger.info("Validating %d chunks before embedding generation", len(chunks))

    if not chunks:

        raise ValueError(
            "No chunks found in chunks.json."
        )

    expected_indices = list(
        range(len(chunks))
    )

    actual_indices = []

    chunk_ids = set()

    for position, chunk in enumerate(
        chunks
    ):

        if not isinstance(
            chunk,
            dict,
        ):

            raise ValueError(
                f"Chunk {position} is not "
                f"a JSON object."
            )

        # ----------------------------------------------------
        # Chunk ID
        # ----------------------------------------------------

        chunk_id = chunk.get(
            "chunk_id"
        )

        if not chunk_id:

            raise ValueError(
                f"Missing chunk_id at "
                f"position {position}."
            )

        if chunk_id in chunk_ids:

            raise ValueError(
                f"Duplicate chunk_id: "
                f"{chunk_id}"
            )

        chunk_ids.add(
            chunk_id
        )

        # ----------------------------------------------------
        # Vector index
        # ----------------------------------------------------

        vector_index = chunk.get(
            "vector_index"
        )

        if vector_index is None:

            raise ValueError(
                f"Missing vector_index "
                f"for {chunk_id}"
            )

        try:

            vector_index = int(
                vector_index
            )

        except (
            ValueError,
            TypeError,
        ):

            raise ValueError(
                f"Invalid vector_index "
                f"for {chunk_id}: "
                f"{vector_index}"
            )

        actual_indices.append(
            vector_index
        )

        if vector_index != position:

            raise ValueError(
                f"Vector ordering mismatch "
                f"for {chunk_id}: "
                f"expected {position}, "
                f"got {vector_index}"
            )

        # ----------------------------------------------------
        # Embedding text
        # ----------------------------------------------------

        embedding_text = chunk.get(
            "embedding_text"
        )

        if not isinstance(
            embedding_text,
            str,
        ):

            raise ValueError(
                f"Missing embedding_text "
                f"for {chunk_id}"
            )

        embedding_text = (
            embedding_text.strip()
        )

        if not embedding_text:

            raise ValueError(
                f"Empty embedding_text "
                f"for {chunk_id}"
            )

        # ----------------------------------------------------
        # Hindi must already be removed.
        # ----------------------------------------------------

        if contains_hindi(
            embedding_text
        ):

            raise ValueError(
                f"Hindi/Devanagari text "
                f"found in embedding_text "
                f"for {chunk_id}"
            )

    if actual_indices != expected_indices:
        raise ValueError(
            "Vector indices are not "
            "continuous from 0 to N-1."
        )

    logger.info("Chunk validation passed for %d chunks", len(chunks))


# ============================================================
# BUILD EMBEDDING TEXTS
# ============================================================

def get_embedding_texts(
    chunks: List[Dict[str, Any]]
) -> List[str]:

    texts = []

    for chunk in chunks:

        text = chunk[
            "embedding_text"
        ].strip()

        texts.append(
            text
        )

    return texts


# ============================================================
# CREATE EMBEDDINGS
# ============================================================

def generate_embeddings(texts: List[str]) -> np.ndarray:
    """Generate document vectors using Jina's hosted embeddings API."""
    api_key = os.getenv(API_KEY_ENV)
    if not api_key:
        logger.error("%s is missing; cannot call the embedding API", API_KEY_ENV)
        raise EnvironmentError(
            f"Missing {API_KEY_ENV}. Set this environment variable to your Jina API key."
        )
    if not texts:
        raise ValueError("No texts were provided for embedding generation.")

    logger.info(
        "Starting embedding generation: model=%s, texts=%d, batch_size=%d, normalize=%s",
        MODEL_NAME, len(texts), BATCH_SIZE, NORMALIZE_EMBEDDINGS
    )
    print("\\nGenerating embeddings through Jina API...")
    print(f"Model: {MODEL_NAME}")
    print(f"Texts: {len(texts)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Normalize: {NORMALIZE_EMBEDDINGS}")

    all_embeddings = []
    total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

    with requests.Session() as session:
        session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })

        for batch_start in range(0, len(texts), BATCH_SIZE):
            batch = texts[batch_start:batch_start + BATCH_SIZE]
            batch_number = batch_start // BATCH_SIZE + 1
            payload = {
                "model": MODEL_NAME,
                "task": "retrieval.passage",
                "input": batch,
                "embedding_type": "float",
            }

            for attempt in range(1, 5):
                try:
                    response = session.post(API_URL, json=payload, timeout=120)
                except requests.RequestException as exc:
                    if attempt == 4:
                        logger.exception(
                            "Network request failed for embedding batch %d/%d",
                            batch_number, total_batches
                        )
                        raise RuntimeError(
                            f"Network error on batch {batch_number}/{total_batches}: {exc}"
                        ) from exc
                    logger.warning(
                        "Network error on batch %d/%d (attempt %d/4); retrying",
                        batch_number, total_batches, attempt
                    )
                    time.sleep(2 ** attempt)
                    continue

                if response.status_code == 429 or response.status_code >= 500:
                    if attempt == 4:
                        logger.error(
                            "Jina API failed for batch %d/%d with HTTP %s",
                            batch_number, total_batches, response.status_code
                        )
                        raise RuntimeError(
                            f"Jina API error on batch {batch_number}: "
                            f"HTTP {response.status_code}: {response.text[:1000]}"
                        )
                    logger.warning(
                        "Jina API returned HTTP %s for batch %d/%d (attempt %d/4); retrying",
                        response.status_code, batch_number, total_batches, attempt
                    )
                    retry_after = response.headers.get("Retry-After")
                    try:
                        wait = float(retry_after) if retry_after else 2 ** attempt
                    except ValueError:
                        wait = 2 ** attempt
                    time.sleep(min(wait, 30))
                    continue

                if not response.ok:
                    raise RuntimeError(
                        f"Jina API error HTTP {response.status_code}: "
                        f"{response.text[:1500]}"
                    )
                break

            try:
                items = sorted(response.json()["data"], key=lambda item: item["index"])
                vectors = [item["embedding"] for item in items]
            except (ValueError, KeyError, TypeError) as exc:
                raise RuntimeError(
                    f"Unexpected Jina response: {response.text[:1000]}"
                ) from exc

            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Batch {batch_number}: sent {len(batch)} texts, "
                    f"received {len(vectors)} vectors."
                )

            all_embeddings.extend(vectors)
            logger.info(
                "Processed embedding batch %d/%d (%d/%d texts)",
                batch_number, total_batches,
                min(batch_start + len(batch), len(texts)), len(texts)
            )
            print(
                f"Processed batch {batch_number}/{total_batches} "
                f"({min(batch_start + len(batch), len(texts))}/{len(texts)})"
            )

    embeddings = np.asarray(all_embeddings, dtype=np.float32)
    if NORMALIZE_EMBEDDINGS:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms
    logger.info("Embedding generation finished with shape %s", embeddings.shape)
    return embeddings


# ============================================================
# VALIDATE EMBEDDINGS
# ============================================================

def validate_embeddings(
    embeddings: np.ndarray,
    chunks: List[Dict[str, Any]],
) -> None:

    if not isinstance(
        embeddings,
        np.ndarray,
    ):

        raise ValueError(
            "Embeddings are not a "
            "NumPy array."
        )

    if embeddings.ndim != 2:

        raise ValueError(
            f"Expected 2D embeddings, "
            f"got shape {embeddings.shape}"
        )

    if embeddings.shape[0] != len(
        chunks
    ):

        raise ValueError(
            "Embedding/chunk count "
            "mismatch: "
            f"{embeddings.shape[0]} "
            f"embeddings vs "
            f"{len(chunks)} chunks"
        )

    if embeddings.shape[1] <= 0:

        raise ValueError(
            "Invalid embedding dimension."
        )

    # --------------------------------------------------------
    # Check NaN / infinity.
    # --------------------------------------------------------

    if not np.isfinite(
        embeddings
    ).all():

        raise ValueError(
            "Embeddings contain "
            "NaN or infinity."
        )

    # --------------------------------------------------------
    # Check normalization.
    # --------------------------------------------------------

    if NORMALIZE_EMBEDDINGS:

        norms = np.linalg.norm(
            embeddings,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-3,
        ):

            raise ValueError(
                "Embeddings were expected "
                "to be normalized, but "
                "some vector norms are not "
                "approximately 1."
            )

    # --------------------------------------------------------
    # Check dimension.
    # --------------------------------------------------------

    print()
    logger.info(
        "Embedding validation passed: shape=%s, dtype=%s, dimension=%d",
        embeddings.shape, embeddings.dtype, embeddings.shape[1]
    )
    print(
        "Embedding validation passed."
    )

    print(
        f"Shape: {embeddings.shape}"
    )

    print(
        f"Dtype: {embeddings.dtype}"
    )

    print(
        f"Dimension: {embeddings.shape[1]}"
    )


# ============================================================
# BUILD MAPPING
# ============================================================

def build_mapping(
    chunks: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:

    mapping = []

    for position, chunk in enumerate(
        chunks
    ):

        mapping.append(
            {
                "vector_index":
                    position,

                "chunk_id":
                    chunk.get(
                        "chunk_id"
                    ),

                "tender_id":
                    chunk.get(
                        "tender_id"
                    ),

                "bid_number":
                    chunk.get(
                        "bid_number"
                    ),

                "section_id":
                    chunk.get(
                        "section_id"
                    ),

                "section_title":
                    chunk.get(
                        "section_title"
                    ),

                "subsection_id":
                    chunk.get(
                        "subsection_id"
                    ),

                "subsection_title":
                    chunk.get(
                        "subsection_title"
                    ),

                "page_start":
                    chunk.get(
                        "page_start"
                    ),

                "page_end":
                    chunk.get(
                        "page_end"
                    ),

                "word_count":
                    chunk.get(
                        "word_count"
                    ),
            }
        )

    return mapping


# ============================================================
# VALIDATE MAPPING
# ============================================================

def validate_mapping(
    mapping: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
) -> None:

    if len(mapping) != len(
        chunks
    ):

        raise ValueError(
            "Mapping/chunk count mismatch."
        )

    for index, (
        mapping_item,
        chunk,
    ) in enumerate(
        zip(
            mapping,
            chunks,
        )
    ):

        if mapping_item[
            "vector_index"
        ] != index:

            raise ValueError(
                f"Invalid mapping vector "
                f"index at {index}"
            )

        if mapping_item[
            "chunk_id"
        ] != chunk[
            "chunk_id"
        ]:

            raise ValueError(
                f"Mapping chunk mismatch "
                f"at vector {index}"
            )


# ============================================================
# SAVE EMBEDDINGS
# ============================================================

def save_embeddings(
    embeddings: np.ndarray
) -> None:

    EMBEDDINGS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove old file first so there is
    # no stale index data mixed with the
    # newly generated embeddings.
    if EMBEDDINGS_FILE.exists():

        EMBEDDINGS_FILE.unlink()

    np.save(
        EMBEDDINGS_FILE,
        embeddings,
    )
    logger.info("Saved embeddings array to %s (shape=%s)", EMBEDDINGS_FILE, embeddings.shape)


# ============================================================
# SAVE MAPPING
# ============================================================

def save_mapping(
    mapping: List[Dict[str, Any]]
) -> None:

    EMBEDDINGS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if MAPPING_FILE.exists():

        MAPPING_FILE.unlink()

    with MAPPING_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            mapping,
            file,
            ensure_ascii=False,
            indent=2,
        )
    logger.info("Saved chunk mapping to %s (%d entries)", MAPPING_FILE, len(mapping))


# ============================================================
# MAIN
# ============================================================

def main():
    logger.info("Embedding generation script started")

    print(
        "=" * 80
    )

    print(
        "TENDER EMBEDDING GENERATION"
    )

    print(
        "=" * 80
    )

    print()

    print(
        f"Project root: "
        f"{PROJECT_ROOT}"
    )

    print(
        f"Chunks file: "
        f"{CHUNKS_FILE}"
    )

    print(
        f"Embeddings file: "
        f"{EMBEDDINGS_FILE}"
    )

    print(
        f"Mapping file: "
        f"{MAPPING_FILE}"
    )

    print()

    # --------------------------------------------------------
    # Load chunks.
    # --------------------------------------------------------

    chunks = load_chunks()

    print(
        f"Loaded chunks: "
        f"{len(chunks)}"
    )

    # --------------------------------------------------------
    # Validate chunks before embedding.
    # --------------------------------------------------------

    validate_chunks(
        chunks
    )

    logger.info("Chunk validation: PASSED")
    print(
        "Chunk validation: PASSED"
    )

    # --------------------------------------------------------
    # Get the exact text used for embeddings.
    #
    # IMPORTANT:
    # Do NOT reconstruct text here.
    #
    # The chunking stage already created
    # the final embedding_text.
    # --------------------------------------------------------

    texts = get_embedding_texts(
        chunks
    )

    print(
        f"Embedding texts: "
        f"{len(texts)}"
    )

    # --------------------------------------------------------
    # Generate embeddings using the hosted API.
    # --------------------------------------------------------

    embeddings = generate_embeddings(texts)

    # --------------------------------------------------------
    # Validate embeddings.
    # --------------------------------------------------------

    validate_embeddings(
        embeddings,
        chunks,
    )

    # --------------------------------------------------------
    # Build mapping.
    # --------------------------------------------------------

    mapping = build_mapping(
        chunks
    )

    validate_mapping(
        mapping,
        chunks,
    )

    logger.info("Mapping validation passed for %d entries", len(mapping))
    print(
        "Mapping validation: PASSED"
    )

    # --------------------------------------------------------
    # Save.
    # --------------------------------------------------------

    save_embeddings(
        embeddings
    )

    save_mapping(
        mapping
    )

    # --------------------------------------------------------
    # Final summary.
    # --------------------------------------------------------

    print()

    print(
        "=" * 80
    )

    logger.info(
        "Embedding generation completed successfully: chunks=%d, vectors=%d, dimension=%d",
        len(chunks), embeddings.shape[0], embeddings.shape[1]
    )
    print(
        "EMBEDDING GENERATION COMPLETE"
    )

    print(
        "=" * 80
    )

    print()

    print(
        f"Chunks: "
        f"{len(chunks)}"
    )

    print(
        f"Embeddings: "
        f"{embeddings.shape[0]}"
    )

    print(
        f"Dimension: "
        f"{embeddings.shape[1]}"
    )

    print(
        f"Normalized: "
        f"{NORMALIZE_EMBEDDINGS}"
    )

    print()

    print(
        f"Saved embeddings:"
    )

    print(
        f"  {EMBEDDINGS_FILE}"
    )

    print()

    print(
        f"Saved mapping:"
    )

    print(
        f"  {MAPPING_FILE}"
    )

    print()

    print(
        "Vector mapping:"
    )

    print(
        "  vector_index 0 -> chunks[0]"
    )

    print(
        "  vector_index 1 -> chunks[1]"
    )

    print(
        "  ..."
    )

    print(
        f"  vector_index "
        f"{len(chunks) - 1} "
        f"-> chunks[{len(chunks) - 1}]"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()