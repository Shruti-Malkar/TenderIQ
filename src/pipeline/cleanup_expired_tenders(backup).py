"""
Remove expired tenders from the shared TenderIQ dataset, with strict alignment checks.

A tender is considered expired when its Bid End Date/Time is earlier than
the current machine-local time. The script removes every chunk belonging to
that bid from:
    data/processed/chunks/chunks.json
    data/processed/embeddings/chunk_mapping.json
    data/processed/embeddings/embeddings.npy
    data/processed/vector_store/faiss.index

Before modifying production files, it creates a timestamped backup of all
four artifacts under data/processed/backups/expired_cleanup_<timestamp>/.

Run from the project root:
    python src/pipeline/cleanup_expired_tenders.py

Dry-run (reports what would be removed, without changing files):
    python src/pipeline/cleanup_expired_tenders.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np


# This file is expected to be located at <project-root>/src/pipeline/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = PROJECT_ROOT / "data/processed/chunks/chunks.json"
MAPPING_FILE = PROJECT_ROOT / "data/processed/embeddings/chunk_mapping.json"
EMBEDDINGS_FILE = PROJECT_ROOT / "data/processed/embeddings/embeddings.npy"
FAISS_FILE = PROJECT_ROOT / "data/processed/vector_store/faiss.index"
BACKUP_ROOT = PROJECT_ROOT / "data/processed/backups"

EXPECTED_DIMENSION = 768
BID_END_FIELD_NAMES = {
    "bid end date time",
    "bid end date",
    "bid closing date",
    "bid closing date time",
}


def normalize_field_name(value: Any) -> str:
    """Normalize field names so small punctuation/capitalization differences match."""
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_chunks_root(data: Any) -> list[dict]:
    """Accept the project's usual {'chunks': [...]} format or a plain list."""
    if isinstance(data, dict):
        chunks = data.get("chunks")
        if chunks is None and isinstance(data.get("data"), list):
            chunks = data["data"]
    elif isinstance(data, list):
        chunks = data
    else:
        chunks = None

    if not isinstance(chunks, list):
        raise ValueError("chunks.json must be a list or a dictionary containing a 'chunks' list.")

    if not all(isinstance(chunk, dict) for chunk in chunks):
        raise ValueError("chunks.json contains a non-object chunk entry.")

    return chunks


def chunk_tender_key(record: dict) -> str | None:
    """
    Return the strongest available tender identifier.

    Prefer the public GeM bid number. Some records only have source.document;
    tender_id is the final fallback.
    """
    source = record.get("source")
    source_document = source.get("document") if isinstance(source, dict) else None

    for value in (
        record.get("bid_number"),
        source_document,
        record.get("tender_id"),
    ):
        text = str(value or "").strip()
        if text:
            return text
    return None


def parse_bid_end_datetime(value: Any) -> datetime | None:
    """
    Parse common GeM date/time values.

    A date with no time is treated as expiring at the end of that date.
    Returned values are naive datetimes and are compared to datetime.now(),
    so the machine running TenderIQ should use the correct local timezone.
    """
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    # First try the complete value, including an optional time.
    formats = (
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y-%m-%d",
    )

    # Remove a trailing timezone marker if a value contains one; tender
    # documents normally use local date/time without a timezone.
    candidate = text.replace(" IST", "").strip()
    for fmt in formats:
        try:
            parsed = datetime.strptime(candidate, fmt)
            if fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d"):
                parsed = parsed.replace(hour=23, minute=59, second=59)
            return parsed
        except ValueError:
            continue

    # Fallback: find a date and optional time embedded in a longer string.
    match = re.search(
        r"(\d{1,4}[-/]\d{1,2}[-/]\d{1,4})"
        r"(?:\s+(\d{1,2}:\d{2}(?::\d{2})?))?",
        candidate,
    )
    if match:
        date_part = match.group(1)
        time_part = match.group(2)
        for date_fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d"):
            try:
                parsed_date = datetime.strptime(date_part, date_fmt)
                if time_part:
                    for time_fmt in ("%H:%M:%S", "%H:%M"):
                        try:
                            parsed_time = datetime.strptime(time_part, time_fmt).time()
                            return datetime.combine(parsed_date.date(), parsed_time)
                        except ValueError:
                            pass
                return parsed_date.replace(hour=23, minute=59, second=59)
            except ValueError:
                pass

    return None


def get_bid_end_datetime(chunk: dict) -> datetime | None:
    """Read Bid End Date/Time from structured_fields, then fall back to chunk text."""
    fields = chunk.get("structured_fields", [])
    if isinstance(fields, dict):
        fields = [fields]

    if isinstance(fields, list):
        for field in fields:
            if not isinstance(field, dict):
                continue
            name = normalize_field_name(
                field.get("normalized_field") or field.get("field")
            )
            if name in BID_END_FIELD_NAMES:
                parsed = parse_bid_end_datetime(field.get("value"))
                if parsed:
                    return parsed

    text = str(chunk.get("text") or "")
    match = re.search(
        r"Bid\s+(?:End|Closing)\s+Date(?:/Time|\s+Time)?\s*[|:]\s*"
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{4}"
        r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return parse_bid_end_datetime(match.group(1))

    # Some chunks keep the original bid date in a nested source object.
    source = chunk.get("source")
    if isinstance(source, dict):
        parsed = parse_bid_end_datetime(
            source.get("bid_end_date") or source.get("bid_end_datetime")
        )
        if parsed:
            return parsed

    return None


def read_chunk_data(chunks_path: Path) -> tuple[Any, list[dict]]:
    root = load_json(chunks_path)
    return root, extract_chunks_root(root)


def build_expiry_map(chunks: list[dict], now: datetime) -> tuple[dict[str, datetime], set[str]]:
    """
    Return (known_expiry_by_tender, expired_tender_keys).

    The first valid closing date found for a tender is used. If multiple
    chunks expose the same tender's date, the earliest parsed value is kept.
    """
    expiry_by_tender: dict[str, datetime] = {}

    for chunk in chunks:
        key = chunk_tender_key(chunk)
        if not key:
            continue

        expiry = get_bid_end_datetime(chunk)
        if expiry is None:
            continue

        previous = expiry_by_tender.get(key)
        if previous is None or expiry < previous:
            expiry_by_tender[key] = expiry

    expired = {
        tender_key
        for tender_key, expiry in expiry_by_tender.items()
        if expiry < now
    }
    return expiry_by_tender, expired


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.flush()
    temp_path.replace(path)


def create_backup(paths: list[Path]) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_dir = BACKUP_ROOT / f"expired_cleanup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    for path in paths:
        shutil.copy2(path, backup_dir / path.name)
    return backup_dir


def cleanup_expired_tenders(
    *,
    dry_run: bool = False,
    chunks_path: Path = CHUNKS_FILE,
    mapping_path: Path = MAPPING_FILE,
    embeddings_path: Path = EMBEDDINGS_FILE,
    faiss_path: Path = FAISS_FILE,
) -> dict:
    """Remove expired tender records from all four aligned production artifacts."""
    paths = [chunks_path, mapping_path, embeddings_path, faiss_path]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot clean expired tenders because required artifacts are missing:\n"
            + "\n".join(missing)
        )

    print("=" * 78)
    print("TENDERIQ EXPIRED-TENDER CLEANUP")
    print("=" * 78)
    now = datetime.now()
    print(f"Current local time: {now:%Y-%m-%d %H:%M:%S}")

    chunks_root, chunks = read_chunk_data(chunks_path)
    mapping = load_json(mapping_path)
    if not isinstance(mapping, list) or not all(isinstance(item, dict) for item in mapping):
        raise ValueError("chunk_mapping.json must contain a list of mapping objects.")

    embeddings = np.load(embeddings_path, allow_pickle=False)
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings.npy must be 2D; got shape {embeddings.shape}.")
    if embeddings.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION}-dimensional embeddings; got {embeddings.shape[1]}."
        )

    index = faiss.read_index(str(faiss_path))

    # Never risk editing an inconsistent dataset.
    if len(chunks) != len(mapping):
        raise ValueError(
            f"Chunk/mapping count mismatch: {len(chunks)} chunks vs {len(mapping)} mappings."
        )
    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            f"Chunk/embedding count mismatch: {len(chunks)} chunks vs {embeddings.shape[0]} rows."
        )
    if len(chunks) != index.ntotal:
        raise ValueError(
            f"Chunk/FAISS count mismatch: {len(chunks)} chunks vs {index.ntotal} vectors."
        )
    if index.d != embeddings.shape[1]:
        raise ValueError(
            f"FAISS/embedding dimension mismatch: {index.d} vs {embeddings.shape[1]}."
        )

    # Verify that FAISS row i is the same vector as embeddings.npy row i.
    # Counts and dimensions alone cannot guarantee row alignment.
    try:
        indexed_vectors = index.reconstruct_n(0, index.ntotal)
    except Exception as exc:
        raise ValueError(
            "Cannot verify FAISS vector order/content; refusing to modify the dataset."
        ) from exc

    expected_vectors = np.asarray(embeddings, dtype=np.float32)
    if indexed_vectors.shape != expected_vectors.shape or not np.allclose(
        indexed_vectors, expected_vectors, rtol=1e-4, atol=1e-5
    ):
        raise ValueError(
            "FAISS vectors do not match embeddings.npy row-by-row. "
            "No files were changed; verify/rebuild the index before cleanup."
        )

    # Ensure mapping rows identify the vector rows and every vector index exists once.
    mapping_by_index: dict[int, dict] = {}
    for item in mapping:
        try:
            vector_index = int(item["vector_index"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Invalid vector_index in mapping record: {item!r}")
        if vector_index in mapping_by_index:
            raise ValueError(f"Duplicate vector_index in mapping: {vector_index}")
        mapping_by_index[vector_index] = item

    expected_indices = set(range(len(mapping)))
    if set(mapping_by_index) != expected_indices:
        raise ValueError("chunk_mapping.json vector_index values must be exactly 0..N-1.")

    chunk_by_id: dict[str, dict] = {}
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id") or "").strip()
        if not chunk_id:
            raise ValueError("A chunk is missing chunk_id; refusing to risk deleting wrong vectors.")
        if chunk_id in chunk_by_id:
            raise ValueError(f"Duplicate chunk_id in chunks.json: {chunk_id}")
        chunk_by_id[chunk_id] = chunk

    mapping_chunk_ids = [
        str(item.get("chunk_id") or "").strip() for item in mapping
    ]
    if any(not chunk_id for chunk_id in mapping_chunk_ids):
        raise ValueError("A mapping entry is missing chunk_id; refusing cleanup.")
    if len(set(mapping_chunk_ids)) != len(mapping_chunk_ids):
        raise ValueError("Duplicate chunk_id in chunk_mapping.json; refusing cleanup.")
    if set(mapping_chunk_ids) != set(chunk_by_id):
        raise ValueError(
            "The chunk IDs in chunks.json and chunk_mapping.json do not match "
            "exactly; no files were changed."
        )

    # Map each tender to its bid end date. Missing dates are not treated as expired.
    expiry_by_tender, expired_keys = build_expiry_map(chunks, now)

    print(f"Total chunks before cleanup : {len(chunks)}")
    print(f"Tenders with readable dates : {len(expiry_by_tender)}")
    print(f"Expired tenders detected   : {len(expired_keys)}")

    for key in sorted(expiry_by_tender):
        expiry = expiry_by_tender[key]
        status = "EXPIRED" if key in expired_keys else "ACTIVE"
        print(f"  [{status}] {key} — bid end: {expiry:%Y-%m-%d %H:%M:%S}")

    if not expired_keys:
        print("No expired tenders found. The four main files were not changed.")
        return {
            "expired_tenders": [],
            "removed_chunks": 0,
            "remaining_chunks": len(chunks),
            "dry_run": dry_run,
            "backup_dir": None,
        }

    # Associate every vector/mapping with the corresponding chunk, then preserve
    # the vector order. This avoids accidentally deleting the wrong embedding.
    retained_mapping: list[dict] = []
    retained_chunks: list[dict] = []
    retained_row_indices: list[int] = []
    removed_chunk_ids: set[str] = set()

    for old_index in range(len(mapping)):
        item = mapping_by_index[old_index]
        chunk_id = str(item.get("chunk_id") or "").strip()
        chunk = chunk_by_id.get(chunk_id)
        if chunk is None:
            raise ValueError(
                f"Mapping references chunk_id {chunk_id!r}, which is missing from chunks.json."
            )

        key = chunk_tender_key(chunk) or chunk_tender_key(item)
        if key in expired_keys:
            removed_chunk_ids.add(chunk_id)
            continue

        retained_row_indices.append(old_index)
        retained_chunks.append(chunk)
        retained_mapping.append(dict(item))

    removed_count = len(chunks) - len(retained_chunks)
    if removed_count == 0:
        print(
            "Expired bids were detected, but no mapping rows matched them. "
            "No files were changed; check bid_number/source.document fields."
        )
        return {
            "expired_tenders": sorted(expired_keys),
            "removed_chunks": 0,
            "remaining_chunks": len(chunks),
            "dry_run": dry_run,
            "backup_dir": None,
        }

    # Keep embeddings in the exact same order as the retained mapping rows.
    if retained_row_indices:
        retained_embeddings = np.asarray(
            embeddings[retained_row_indices], dtype=np.float32
        )
    else:
        retained_embeddings = np.empty((0, embeddings.shape[1]), dtype=np.float32)

    # The project indexer uses IndexFlatIP over normalized 768-d BGE embeddings.
    # Rebuild rather than relying on remove_ids support or stale internal IDs.
    rebuilt_index = faiss.IndexFlatIP(embeddings.shape[1])
    if len(retained_embeddings):
        rebuilt_index.add(np.ascontiguousarray(retained_embeddings, dtype=np.float32))

    # Reassign indices consistently in both JSON files.
    for new_index, item in enumerate(retained_mapping):
        item["vector_index"] = new_index
    for new_index, chunk in enumerate(retained_chunks):
        chunk["vector_index"] = new_index

    if len(retained_chunks) != len(retained_mapping):
        raise RuntimeError("Internal cleanup error: retained chunk/mapping counts differ.")
    if len(retained_chunks) != retained_embeddings.shape[0]:
        raise RuntimeError("Internal cleanup error: retained chunk/embedding counts differ.")
    if len(retained_chunks) != rebuilt_index.ntotal:
        raise RuntimeError("Internal cleanup error: retained chunk/FAISS counts differ.")

    if dry_run:
        print()
        print(f"DRY RUN: would remove {removed_count} chunks.")
        print(f"Chunks remaining: {len(retained_chunks)}")
        print("No files were changed.")
        return {
            "expired_tenders": sorted(expired_keys),
            "removed_chunks": removed_count,
            "remaining_chunks": len(retained_chunks),
            "dry_run": True,
            "backup_dir": None,
        }

    # Preserve any extra top-level fields in a dictionary-form chunks.json.
    if isinstance(chunks_root, dict):
        new_chunks_root = dict(chunks_root)
        if "chunks" in new_chunks_root:
            new_chunks_root["chunks"] = retained_chunks
        elif isinstance(new_chunks_root.get("data"), list):
            new_chunks_root["data"] = retained_chunks
        else:
            new_chunks_root["chunks"] = retained_chunks
    else:
        new_chunks_root = retained_chunks

    backup_dir = create_backup(paths)
    print(f"Backup created: {backup_dir}")

    # Write to temporary files first, then replace. Restore backups on failure.
    chunks_tmp = chunks_path.with_name(chunks_path.name + ".cleanup.tmp")
    mapping_tmp = mapping_path.with_name(mapping_path.name + ".cleanup.tmp")
    embeddings_tmp = embeddings_path.with_name(embeddings_path.name + ".cleanup.tmp")
    faiss_tmp = faiss_path.with_name(faiss_path.name + ".cleanup.tmp")
    temp_paths = [chunks_tmp, mapping_tmp, embeddings_tmp, faiss_tmp]

    try:
        with chunks_tmp.open("w", encoding="utf-8") as handle:
            json.dump(new_chunks_root, handle, ensure_ascii=False, indent=2)
            handle.flush()

        with mapping_tmp.open("w", encoding="utf-8") as handle:
            json.dump(retained_mapping, handle, ensure_ascii=False, indent=2)
            handle.flush()

        with embeddings_tmp.open("wb") as handle:
            np.save(handle, retained_embeddings)

        faiss.write_index(rebuilt_index, str(faiss_tmp))

        for temp_path, destination in zip(temp_paths, paths):
            temp_path.replace(destination)

    except Exception:
        # Restore every production file from the backup if a replacement fails.
        for path in paths:
            backup_file = backup_dir / path.name
            if backup_file.is_file():
                shutil.copy2(backup_file, path)
        for temp_path in temp_paths:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    print()
    print(f"Expired tenders removed : {len(expired_keys)}")
    print(f"Chunks removed          : {removed_count}")
    print(f"Chunks remaining        : {len(retained_chunks)}")
    print(f"Embeddings remaining    : {retained_embeddings.shape}")
    print(f"FAISS vectors remaining : {rebuilt_index.ntotal}")
    print("Cleanup completed successfully.")

    return {
        "expired_tenders": sorted(expired_keys),
        "removed_chunks": removed_count,
        "remaining_chunks": len(retained_chunks),
        "dry_run": False,
        "backup_dir": str(backup_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Remove expired tenders from the four shared TenderIQ artifacts."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report expired tenders; do not change any files.",
    )
    args = parser.parse_args()

    try:
        cleanup_expired_tenders(dry_run=args.dry_run)
    except Exception as exc:
        print(f"\nERROR: expired-tender cleanup failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
