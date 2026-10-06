from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# FILE PATHS
# ============================================================

AUTH_DB = (
    PROJECT_ROOT
    / "data"
    / "users.db"
)

CHUNKS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks"
    / "chunks.json"
)

EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "embeddings"
    / "embeddings.npy"
)

MAPPING_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "embeddings"
    / "chunk_mapping.json"
)

FAISS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "vector_store"
    / "faiss.index"
)

BACKUP_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "backups"
)


# ============================================================
# CONFIG
# ============================================================

EXPECTED_DIMENSION = 384


# ============================================================
# LOAD JSON
# ============================================================

def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"File not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


# ============================================================
# SAVE JSON
# ============================================================

def save_json(
    path: Path,
    data,
) -> None:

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


# ============================================================
# LOAD CHUNKS
# ============================================================

def load_chunks():
    data = load_json(
        CHUNKS_FILE
    )

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        chunks = data.get(
            "chunks"
        )

        if isinstance(chunks, list):
            return chunks

    raise ValueError(
        "Invalid chunks.json format."
    )


# ============================================================
# PARSE DATABASE DATE
# ============================================================

def parse_database_datetime(
    value,
):
    if not value:
        return None

    value = str(value).strip()

    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y",
    ]

    for fmt in formats:

        try:
            return datetime.strptime(
                value,
                fmt,
            )

        except ValueError:
            continue

    return None


# ============================================================
# FIND EXPIRED TENDERS
# ============================================================

def find_expired_tenders():

    if not AUTH_DB.exists():
        raise FileNotFoundError(
            f"Database not found:\n{AUTH_DB}"
        )

    conn = sqlite3.connect(
        AUTH_DB
    )

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT tender_id, closing_date
        FROM tenders
        """
    )

    rows = cursor.fetchall()

    conn.close()

    now = datetime.now()

    expired = []

    for tender_id, closing_date in rows:

        closing_datetime = (
            parse_database_datetime(
                closing_date
            )
        )

        if closing_datetime is None:
            print(
                f"[WARNING] Could not parse "
                f"closing date for {tender_id}: "
                f"{closing_date}"
            )
            continue

        if closing_datetime < now:

            expired.append(
                {
                    "tender_id": tender_id,
                    "closing_date": closing_date,
                }
            )

    return expired


# ============================================================
# CREATE BACKUP
# ============================================================

def create_backup():

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup_dir = (
        BACKUP_ROOT
        / f"expired_cleanup_{timestamp}"
    )

    backup_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    files_to_backup = [
        AUTH_DB,
        CHUNKS_FILE,
        EMBEDDINGS_FILE,
        MAPPING_FILE,
        FAISS_FILE,
    ]

    for source in files_to_backup:

        if source.exists():

            destination = (
                backup_dir
                / source.name
            )

            shutil.copy2(
                source,
                destination,
            )

    print()
    print(
        f"Backup created:\n{backup_dir}"
    )

    return backup_dir


# ============================================================
# REMOVE EXPIRED DATA
# ============================================================

def remove_expired_data(
    expired_tenders,
):

    expired_ids = {
        str(item["tender_id"]).strip()
        for item in expired_tenders
    }

    print()
    print(
        "Expired tender IDs:"
    )

    for tender_id in expired_ids:
        print(
            f"  - {tender_id}"
        )

    # --------------------------------------------------------
    # LOAD CURRENT DATA
    # --------------------------------------------------------

    chunks = load_chunks()

    mapping = load_json(
        MAPPING_FILE
    )

    embeddings = np.load(
        EMBEDDINGS_FILE
    ).astype(
        np.float32,
        copy=False,
    )

    index = faiss.read_index(
        str(FAISS_FILE)
    )

    # --------------------------------------------------------
    # BASIC VALIDATION
    # --------------------------------------------------------

    if len(chunks) != len(mapping):
        raise ValueError(
            "Chunk/mapping count mismatch."
        )

    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            "Chunk/embedding count mismatch."
        )

    if len(chunks) != index.ntotal:
        raise ValueError(
            "Chunk/FAISS count mismatch."
        )

    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must be 2-dimensional."
        )

    if embeddings.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            "Unexpected embedding dimension: "
            f"{embeddings.shape[1]}"
        )

    # --------------------------------------------------------
    # FIND CHUNKS TO KEEP
    # --------------------------------------------------------

    keep_positions = []
    removed_positions = []

    for position, chunk in enumerate(chunks):

        tender_id = str(
            chunk.get("tender_id") or ""
        ).strip()

        if tender_id in expired_ids:

            removed_positions.append(
                position
            )

        else:

            keep_positions.append(
                position
            )

    print()
    print(
        f"Total chunks before cleanup : "
        f"{len(chunks)}"
    )

    print(
        f"Chunks to remove             : "
        f"{len(removed_positions)}"
    )

    print(
        f"Chunks remaining              : "
        f"{len(keep_positions)}"
    )

    if not removed_positions:

        print()
        print(
            "No matching chunks found for "
            "the expired tenders."
        )

        return

    # --------------------------------------------------------
    # FILTER CHUNKS
    # --------------------------------------------------------

    new_chunks = [
        chunks[position]
        for position in keep_positions
    ]

    # --------------------------------------------------------
    # FILTER EMBEDDINGS
    # --------------------------------------------------------

    new_embeddings = embeddings[
        keep_positions
    ]

    # --------------------------------------------------------
    # REBUILD MAPPING
    # --------------------------------------------------------

    new_mapping = []

    for new_index, old_position in enumerate(
        keep_positions
    ):

        old_mapping_item = mapping[
            old_position
        ]

        item = dict(
            old_mapping_item
        )

        item["vector_index"] = (
            new_index
        )

        item["chunk_id"] = (
            new_chunks[new_index]
            .get("chunk_id")
        )

        item["tender_id"] = (
            new_chunks[new_index]
            .get("tender_id")
        )

        item["bid_number"] = (
            new_chunks[new_index]
            .get("bid_number")
        )

        new_mapping.append(
            item
        )

    # --------------------------------------------------------
    # REBUILD FAISS
    # --------------------------------------------------------

    dimension = (
        new_embeddings.shape[1]
    )

    new_index = faiss.IndexFlatIP(
        dimension
    )

    if len(new_embeddings) > 0:

        new_index.add(
            new_embeddings
        )

    # --------------------------------------------------------
    # VALIDATE NEW DATA
    # --------------------------------------------------------

    if len(new_chunks) != len(
        new_mapping
    ):
        raise ValueError(
            "New chunk/mapping count mismatch."
        )

    if len(new_chunks) != (
        new_embeddings.shape[0]
    ):
        raise ValueError(
            "New chunk/embedding count mismatch."
        )

    if new_index.ntotal != (
        len(new_chunks)
    ):
        raise ValueError(
            "New FAISS/chunk count mismatch."
        )

    for position, item in enumerate(
        new_mapping
    ):

        if item.get(
            "vector_index"
        ) != position:

            raise ValueError(
                "Invalid rebuilt vector index "
                f"at position {position}."
            )

    # --------------------------------------------------------
    # SAVE PROCESSED DATA
    # --------------------------------------------------------

    save_json(
        CHUNKS_FILE,
        {
            "chunks": new_chunks
        },
    )

    save_json(
        MAPPING_FILE,
        new_mapping,
    )

    np.save(
        EMBEDDINGS_FILE,
        new_embeddings,
    )

    faiss.write_index(
        new_index,
        str(FAISS_FILE),
    )

    # --------------------------------------------------------
    # REMOVE FROM DATABASE
    # --------------------------------------------------------

    conn = sqlite3.connect(
        AUTH_DB
    )

    cursor = conn.cursor()

    for tender_id in expired_ids:

        cursor.execute(
            """
            DELETE FROM notifications
            WHERE tender_id = ?
            """,
            (tender_id,),
        )

        cursor.execute(
            """
            DELETE FROM tenders
            WHERE tender_id = ?
            """,
            (tender_id,),
        )

    conn.commit()
    conn.close()

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    reloaded_chunks = load_chunks()

    reloaded_mapping = load_json(
        MAPPING_FILE
    )

    reloaded_embeddings = np.load(
        EMBEDDINGS_FILE
    )

    reloaded_index = faiss.read_index(
        str(FAISS_FILE)
    )

    if len(reloaded_chunks) != (
        len(reloaded_mapping)
    ):
        raise ValueError(
            "Final chunk/mapping validation failed."
        )

    if len(reloaded_chunks) != (
        len(reloaded_embeddings)
    ):
        raise ValueError(
            "Final chunk/embedding validation failed."
        )

    if len(reloaded_chunks) != (
        reloaded_index.ntotal
    ):
        raise ValueError(
            "Final FAISS/chunk validation failed."
        )

    for position, item in enumerate(
        reloaded_mapping
    ):

        if item.get(
            "vector_index"
        ) != position:

            raise ValueError(
                "Final mapping index validation failed."
            )

    # Check expired tender is gone
    remaining_expired_chunks = [
        chunk
        for chunk in reloaded_chunks
        if str(
            chunk.get("tender_id") or ""
        ).strip() in expired_ids
    ]

    if remaining_expired_chunks:

        raise ValueError(
            "Expired tender data still exists "
            "in chunks.json."
        )

    print()
    print("=" * 70)
    print(
        "EXPIRED TENDER CLEANUP COMPLETED"
    )
    print("=" * 70)

    print()
    print(
        f"Chunks remaining     : "
        f"{len(reloaded_chunks)}"
    )

    print(
        f"Embeddings remaining : "
        f"{len(reloaded_embeddings)}"
    )

    print(
        f"FAISS vectors        : "
        f"{reloaded_index.ntotal}"
    )

    print()
    print(
        "Validation: PASSED"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Remove expired tenders from "
            "TenderIQ RAG data."
        )
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Only show expired tenders. "
            "Do not modify any files."
        ),
    )

    args = parser.parse_args()

    print("=" * 70)
    print(
        "TENDERIQ EXPIRED TENDER CLEANUP"
    )
    print("=" * 70)

    print()
    print(
        f"Project root: {PROJECT_ROOT}"
    )

    print(
        f"Database: {AUTH_DB}"
    )

    print(
        f"Chunks: {CHUNKS_FILE}"
    )

    print(
        f"Embeddings: {EMBEDDINGS_FILE}"
    )

    print(
        f"Mapping: {MAPPING_FILE}"
    )

    print(
        f"FAISS: {FAISS_FILE}"
    )

    # --------------------------------------------------------
    # FIND EXPIRED TENDERS
    # --------------------------------------------------------

    expired_tenders = (
        find_expired_tenders()
    )

    print()
    print(
        f"Expired tenders found: "
        f"{len(expired_tenders)}"
    )

    if not expired_tenders:

        print()
        print(
            "No expired tenders found."
        )

        return

    for tender in expired_tenders:

        print(
            f"  {tender['tender_id']} "
            f"-> {tender['closing_date']}"
        )

    # --------------------------------------------------------
    # DRY RUN
    # --------------------------------------------------------

    if args.dry_run:

        print()
        print(
            "DRY RUN: No files were modified."
        )

        return

    # --------------------------------------------------------
    # BACKUP
    # --------------------------------------------------------

    create_backup()

    # --------------------------------------------------------
    # ACTUAL CLEANUP
    # --------------------------------------------------------

    remove_expired_data(
        expired_tenders
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()