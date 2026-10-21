from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import numpy as np


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_DIMENSION = 768
NORMALIZATION_TOLERANCE = 1e-3


# ============================================================
# HELPERS
# ============================================================

def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"File not found:\n{path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )


def load_chunks(path: Path):
    data = load_json(path)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        chunks = data.get("chunks")

        if isinstance(chunks, list):
            return chunks

    raise ValueError(
        f"Invalid chunks format:\n{path}"
    )


# ============================================================
# VALIDATE NEW DATA
# ============================================================

def validate_new_data(
    chunks,
    mapping,
    embeddings,
) -> None:

    print()
    print("Validating new tender data...")

    if not chunks:
        raise ValueError(
            "New chunks are empty."
        )

    if not isinstance(mapping, list):
        raise ValueError(
            "New mapping must be a list."
        )

    if len(chunks) != len(mapping):
        raise ValueError(
            "New chunk/mapping count mismatch: "
            f"{len(chunks)} != {len(mapping)}"
        )

    if not isinstance(embeddings, np.ndarray):
        raise ValueError(
            "New embeddings must be a NumPy array."
        )

    if embeddings.ndim != 2:
        raise ValueError(
            f"New embeddings must be 2D. "
            f"Got {embeddings.shape}"
        )

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "New embedding/chunk count mismatch: "
            f"{embeddings.shape[0]} != {len(chunks)}"
        )

    if embeddings.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            "New embedding dimension mismatch: "
            f"expected {EXPECTED_DIMENSION}, "
            f"got {embeddings.shape[1]}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "New embeddings contain NaN or infinity."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=NORMALIZATION_TOLERANCE,
    ):
        raise ValueError(
            "New embeddings are not normalized."
        )

    chunk_ids = set()

    for position, (
        chunk,
        mapping_item,
    ) in enumerate(
        zip(chunks, mapping)
    ):

        if not isinstance(chunk, dict):
            raise ValueError(
                f"Invalid chunk at position {position}."
            )

        if not isinstance(mapping_item, dict):
            raise ValueError(
                f"Invalid mapping at position {position}."
            )

        chunk_id = chunk.get("chunk_id")

        if not chunk_id:
            raise ValueError(
                f"Missing chunk_id at position {position}."
            )

        if chunk_id in chunk_ids:
            raise ValueError(
                f"Duplicate new chunk_id: {chunk_id}"
            )

        chunk_ids.add(chunk_id)

        mapping_index = mapping_item.get(
            "vector_index"
        )

        if mapping_index != position:
            raise ValueError(
                f"New mapping vector_index mismatch "
                f"at position {position}: "
                f"got {mapping_index}"
            )

        if mapping_item.get("chunk_id") != chunk_id:
            raise ValueError(
                f"Chunk/mapping ID mismatch "
                f"at position {position}"
            )

    print(
        f"New chunks: {len(chunks)}"
    )

    print(
        f"New embeddings: {embeddings.shape}"
    )

    print(
        "New data validation: PASSED"
    )


# ============================================================
# VALIDATE PRODUCTION DATA
# ============================================================

def validate_existing_data(
    chunks,
    mapping,
    embeddings,
    index,
) -> None:

    print()
    print("Validating existing data...")

    if len(chunks) != len(mapping):
        raise ValueError(
            "Existing chunk/mapping mismatch: "
            f"{len(chunks)} != {len(mapping)}"
        )

    if embeddings.ndim != 2:
        raise ValueError(
            f"Existing embeddings must be 2D. "
            f"Got {embeddings.shape}"
        )

    if embeddings.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            "Existing embedding dimension mismatch: "
            f"expected {EXPECTED_DIMENSION}, "
            f"got {embeddings.shape[1]}"
        )

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Existing embedding/chunk mismatch: "
            f"{embeddings.shape[0]} != {len(chunks)}"
        )

    if index.d != EXPECTED_DIMENSION:
        raise ValueError(
            "Existing FAISS dimension mismatch: "
            f"expected {EXPECTED_DIMENSION}, "
            f"got {index.d}"
        )

    if index.ntotal != len(chunks):
        raise ValueError(
            "Existing FAISS/chunk mismatch: "
            f"{index.ntotal} != {len(chunks)}"
        )

    print(
        f"Existing chunks: {len(chunks)}"
    )

    print(
        f"Existing embeddings: {embeddings.shape}"
    )

    print(
        f"Existing FAISS vectors: {index.ntotal}"
    )

    print(
        "Existing data validation: PASSED"
    )


# ============================================================
# SHIFT NEW MAPPING INDICES
# ============================================================

def shift_mapping_indices(
    mapping,
    offset: int,
):
    shifted = []

    for item in mapping:
        new_item = dict(item)

        old_index = new_item["vector_index"]

        new_item["vector_index"] = (
            old_index + offset
        )

        shifted.append(new_item)

    return shifted


# ============================================================
# CHECK CHUNK ID COLLISIONS
# ============================================================

def validate_no_chunk_collisions(
    existing_chunks,
    new_chunks,
) -> None:

    existing_ids = {
        chunk.get("chunk_id")
        for chunk in existing_chunks
    }

    for chunk in new_chunks:

        chunk_id = chunk.get("chunk_id")

        if chunk_id in existing_ids:
            raise ValueError(
                "Chunk ID already exists in "
                f"existing data: {chunk_id}"
            )

    print(
        "Chunk ID collision check: PASSED"
    )


# ============================================================
# INCREMENTAL UPDATE
# ============================================================

def incremental_update(
    existing_chunks,
    existing_mapping,
    existing_embeddings,
    existing_index,
    new_chunks,
    new_mapping,
    new_embeddings,
):

    old_count = len(
        existing_chunks
    )

    new_count = len(
        new_chunks
    )

    print()
    print("=" * 80)
    print("INCREMENTAL FAISS UPDATE")
    print("=" * 80)

    print()
    print(
        f"Existing vectors : {old_count}"
    )

    print(
        f"New vectors      : {new_count}"
    )

    print(
        f"Expected total   : "
        f"{old_count + new_count}"
    )

    # --------------------------------------------------------
    # Shift vector indices in the new mapping.
    # --------------------------------------------------------

    shifted_mapping = shift_mapping_indices(
        new_mapping,
        old_count,
    )

    # --------------------------------------------------------
    # Append embeddings.
    # --------------------------------------------------------

    combined_embeddings = np.concatenate(
        [
            existing_embeddings,
            new_embeddings,
        ],
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    # --------------------------------------------------------
    # Append chunks.
    # --------------------------------------------------------

    combined_chunks = (
        existing_chunks
        + new_chunks
    )

    # --------------------------------------------------------
    # Append mappings.
    # --------------------------------------------------------

    combined_mapping = (
        existing_mapping
        + shifted_mapping
    )

    # --------------------------------------------------------
    # Add only NEW vectors to FAISS.
    # --------------------------------------------------------

    print()
    print(
        "Adding new vectors to FAISS..."
    )

    existing_index.add(
        new_embeddings
    )

    expected_total = (
        old_count
        + new_count
    )

    if existing_index.ntotal != expected_total:
        raise ValueError(
            "FAISS incremental update failed: "
            f"expected {expected_total}, "
            f"got {existing_index.ntotal}"
        )

    # --------------------------------------------------------
    # Validate combined embedding count.
    # --------------------------------------------------------

    if len(combined_chunks) != len(
        combined_mapping
    ):
        raise ValueError(
            "Combined chunk/mapping mismatch."
        )

    if len(combined_chunks) != (
        combined_embeddings.shape[0]
    ):
        raise ValueError(
            "Combined chunk/embedding mismatch."
        )

    if len(combined_chunks) != (
        existing_index.ntotal
    ):
        raise ValueError(
            "Combined data/FAISS mismatch."
        )

    # --------------------------------------------------------
    # Validate final mapping indices.
    # --------------------------------------------------------

    for position, item in enumerate(
        combined_mapping
    ):

        if item.get(
            "vector_index"
        ) != position:

            raise ValueError(
                "Final mapping index mismatch "
                f"at position {position}: "
                f"got {item.get('vector_index')}"
            )

    print()
    print(
        "Incremental update validation: PASSED"
    )

    print(
        f"Final chunks      : "
        f"{len(combined_chunks)}"
    )

    print(
        f"Final embeddings  : "
        f"{combined_embeddings.shape}"
    )

    print(
        f"Final FAISS       : "
        f"{existing_index.ntotal}"
    )

    return (
        combined_chunks,
        combined_mapping,
        combined_embeddings,
        existing_index,
    )


# ============================================================
# SAVE TEST ARTIFACTS
# ============================================================

def save_results(
    chunks,
    mapping,
    embeddings,
    index,
    chunks_output: Path,
    mapping_output: Path,
    embeddings_output: Path,
    faiss_output: Path,
) -> None:

    chunks_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    mapping_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    embeddings_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    faiss_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Save chunks.
    # --------------------------------------------------------

    save_json(
        chunks_output,
        {
            "chunks": chunks
        },
    )

    # --------------------------------------------------------
    # Save mapping.
    # --------------------------------------------------------

    save_json(
        mapping_output,
        mapping,
    )

    # --------------------------------------------------------
    # Save embeddings.
    # --------------------------------------------------------

    np.save(
        embeddings_output,
        embeddings,
    )

    # --------------------------------------------------------
    # Save FAISS.
    # --------------------------------------------------------

    faiss.write_index(
        index,
        str(faiss_output),
    )

    print()
    print("=" * 80)
    print("INCREMENTAL ARTIFACTS SAVED")
    print("=" * 80)

    print()
    print(
        f"Chunks     : {chunks_output}"
    )

    print(
        f"Mapping    : {mapping_output}"
    )

    print(
        f"Embeddings : {embeddings_output}"
    )

    print(
        f"FAISS      : {faiss_output}"
    )


# ============================================================
# RELOAD VALIDATION
# ============================================================

def reload_validate(
    chunks_output: Path,
    mapping_output: Path,
    embeddings_output: Path,
    faiss_output: Path,
) -> None:

    print()
    print("=" * 80)
    print("RELOAD VALIDATION")
    print("=" * 80)

    chunks = load_chunks(
        chunks_output
    )

    mapping = load_json(
        mapping_output
    )

    embeddings = np.load(
        embeddings_output
    )

    index = faiss.read_index(
        str(faiss_output)
    )

    if len(chunks) != len(mapping):
        raise ValueError(
            "Reload chunk/mapping mismatch."
        )

    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            "Reload chunk/embedding mismatch."
        )

    if index.ntotal != len(chunks):
        raise ValueError(
            "Reload FAISS/chunk mismatch."
        )

    if index.d != EXPECTED_DIMENSION:
        raise ValueError(
            "Reload FAISS dimension mismatch."
        )

    for position, item in enumerate(
        mapping
    ):

        if item.get(
            "vector_index"
        ) != position:

            raise ValueError(
                "Reload mapping index mismatch "
                f"at position {position}"
            )

    print()
    print(
        f"Chunks      : {len(chunks)}"
    )

    print(
        f"Embeddings  : {embeddings.shape}"
    )

    print(
        f"FAISS       : {index.ntotal}"
    )

    print(
        f"Dimension   : {index.d}"
    )

    print()
    print(
        "RELOAD VALIDATION: PASSED"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Append a newly processed tender to the shared main chunks, mapping, "
            "embeddings, and FAISS artifacts."
        )
    )

    # --------------------------------------------------------
    # Existing production/test artifacts
    # --------------------------------------------------------

    parser.add_argument(
        "--existing-chunks",
        default=str(PROJECT_ROOT / "data/processed/chunks/chunks.json"),
        help="Main chunks.json (default: data/processed/chunks/chunks.json)",
    )

    parser.add_argument(
        "--existing-mapping",
        default=str(PROJECT_ROOT / "data/processed/embeddings/chunk_mapping.json"),
        help="Main chunk_mapping.json (default: data/processed/embeddings/chunk_mapping.json)",
    )

    parser.add_argument(
        "--existing-embeddings",
        default=str(PROJECT_ROOT / "data/processed/embeddings/embeddings.npy"),
        help="Main embeddings.npy (default: data/processed/embeddings/embeddings.npy)",
    )

    parser.add_argument(
        "--existing-faiss",
        default=str(PROJECT_ROOT / "data/processed/vector_store/faiss.index"),
        help="Main FAISS index (default: data/processed/vector_store/faiss.index)",
    )

    # --------------------------------------------------------
    # New tender artifacts
    # --------------------------------------------------------

    parser.add_argument(
        "--new-chunks",
        required=True,
        help="New tender chunks.json",
    )

    parser.add_argument(
        "--new-mapping",
        required=True,
        help="New tender chunk_mapping.json",
    )

    parser.add_argument(
        "--new-embeddings",
        required=True,
        help="New tender embeddings.npy",
    )

    # --------------------------------------------------------
    # Test output artifacts
    # --------------------------------------------------------

    parser.add_argument(
        "--output-chunks",
        default=None,
        help="Output combined chunks.json (defaults to --existing-chunks)",
    )

    parser.add_argument(
        "--output-mapping",
        default=None,
        help="Output combined chunk_mapping.json (defaults to --existing-mapping)",
    )

    parser.add_argument(
        "--output-embeddings",
        default=None,
        help="Output combined embeddings.npy (defaults to --existing-embeddings)",
    )

    parser.add_argument(
        "--output-faiss",
        default=None,
        help="Output combined FAISS index (defaults to --existing-faiss)",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Convert paths.
    # --------------------------------------------------------

    existing_chunks_path = Path(
        args.existing_chunks
    ).resolve()

    existing_mapping_path = Path(
        args.existing_mapping
    ).resolve()

    existing_embeddings_path = Path(
        args.existing_embeddings
    ).resolve()

    existing_faiss_path = Path(
        args.existing_faiss
    ).resolve()

    new_chunks_path = Path(
        args.new_chunks
    ).resolve()

    new_mapping_path = Path(
        args.new_mapping
    ).resolve()

    new_embeddings_path = Path(
        args.new_embeddings
    ).resolve()

    output_chunks_path = Path(
        args.output_chunks or args.existing_chunks
    ).resolve()

    output_mapping_path = Path(
        args.output_mapping or args.existing_mapping
    ).resolve()

    output_embeddings_path = Path(
        args.output_embeddings or args.existing_embeddings
    ).resolve()

    output_faiss_path = Path(
        args.output_faiss or args.existing_faiss
    ).resolve()

    # --------------------------------------------------------
    # Header.
    # --------------------------------------------------------

    print("=" * 80)
    print("INCREMENTAL TENDER PIPELINE - FAISS TEST")
    print("=" * 80)

    print()
    print(
        f"Existing chunks     : "
        f"{existing_chunks_path}"
    )

    print(
        f"Existing embeddings : "
        f"{existing_embeddings_path}"
    )

    print(
        f"Existing FAISS      : "
        f"{existing_faiss_path}"
    )

    print()
    print(
        f"New chunks          : "
        f"{new_chunks_path}"
    )

    print(
        f"New embeddings      : "
        f"{new_embeddings_path}"
    )

    print()
    print(
        f"Output chunks       : "
        f"{output_chunks_path}"
    )

    print(
        f"Output embeddings   : "
        f"{output_embeddings_path}"
    )

    print(
        f"Output FAISS        : "
        f"{output_faiss_path}"
    )

    # --------------------------------------------------------
    # Load existing data.
    # --------------------------------------------------------

    existing_chunks = load_chunks(
        existing_chunks_path
    )

    existing_mapping = load_json(
        existing_mapping_path
    )

    existing_embeddings = np.load(
        existing_embeddings_path
    ).astype(
        np.float32,
        copy=False,
    )

    existing_index = faiss.read_index(
        str(existing_faiss_path)
    )

    # --------------------------------------------------------
    # Load new data.
    # --------------------------------------------------------

    new_chunks = load_chunks(
        new_chunks_path
    )

    new_mapping = load_json(
        new_mapping_path
    )

    new_embeddings = np.load(
        new_embeddings_path
    ).astype(
        np.float32,
        copy=False,
    )

    # --------------------------------------------------------
    # Validate.
    # --------------------------------------------------------

    validate_existing_data(
        existing_chunks,
        existing_mapping,
        existing_embeddings,
        existing_index,
    )

    validate_new_data(
        new_chunks,
        new_mapping,
        new_embeddings,
    )

    validate_no_chunk_collisions(
        existing_chunks,
        new_chunks,
    )

    # --------------------------------------------------------
    # Incremental update.
    # --------------------------------------------------------

    (
        combined_chunks,
        combined_mapping,
        combined_embeddings,
        updated_index,
    ) = incremental_update(
        existing_chunks,
        existing_mapping,
        existing_embeddings,
        existing_index,
        new_chunks,
        new_mapping,
        new_embeddings,
    )

    # --------------------------------------------------------
    # Save.
    # --------------------------------------------------------

    save_results(
        combined_chunks,
        combined_mapping,
        combined_embeddings,
        updated_index,
        output_chunks_path,
        output_mapping_path,
        output_embeddings_path,
        output_faiss_path,
    )

    # --------------------------------------------------------
    # Reload and validate.
    # --------------------------------------------------------

    reload_validate(
        output_chunks_path,
        output_mapping_path,
        output_embeddings_path,
        output_faiss_path,
    )

    print()
    print("=" * 80)
    print("INCREMENTAL TENDER UPDATE COMPLETE")
    print("=" * 80)

    print()
    print(f"New PDF chunks appended : {len(new_chunks)}")
    print(f"Total chunks now        : {len(combined_chunks)}")
    print(f"Total FAISS vectors     : {updated_index.ntotal}")

    print()
    print("The combined data has been saved to the configured output files.")
    if (
        output_chunks_path == existing_chunks_path
        and output_mapping_path == existing_mapping_path
        and output_embeddings_path == existing_embeddings_path
        and output_faiss_path == existing_faiss_path
    ):
        print("Main artifacts were updated in place.")


if __name__ == "__main__":
    main()