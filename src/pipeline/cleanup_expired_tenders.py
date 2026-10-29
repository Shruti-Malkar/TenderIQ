"""
Remove expired tenders from the local ChromaDB collection and aligned source artifacts.

A tender is expired when its Bid End Date/Time is earlier than the machine-local time.
This script removes matching chunk IDs from:
  - data/vector_db/chroma (collection: tender_chunks)
  - data/processed/chunks/chunks.json
  - data/processed/embeddings/chunk_mapping.json
  - data/processed/embeddings/embeddings.npy

Run from project root:
  python src/pipeline/cleanup_expired_tenders.py --dry-run
  python src/pipeline/cleanup_expired_tenders.py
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

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CHUNKS_FILE = PROJECT_ROOT / "data/processed/chunks/chunks.json"
MAPPING_FILE = PROJECT_ROOT / "data/processed/embeddings/chunk_mapping.json"
EMBEDDINGS_FILE = PROJECT_ROOT / "data/processed/embeddings/embeddings.npy"
BACKUP_ROOT = PROJECT_ROOT / "data/processed/backups"
EXPECTED_DIMENSION = 768
BID_END_FIELD_NAMES = {
    "bid end date",
    "bid end date time",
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
) -> dict:
    """Remove expired tender chunks from ChromaDB and aligned source artifacts."""
    from src.vector_store.chroma_store import get_chroma_collection

    paths = [chunks_path, mapping_path, embeddings_path]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot clean expired tenders because required artifacts are missing:\\n"
            + "\\n".join(missing)
        )

    print("=" * 78)
    print("TENDERIQ CHROMADB EXPIRED-TENDER CLEANUP")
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

    if len(chunks) != len(mapping):
        raise ValueError(f"Chunk/mapping count mismatch: {len(chunks)} vs {len(mapping)}.")
    if len(chunks) != embeddings.shape[0]:
        raise ValueError(f"Chunk/embedding count mismatch: {len(chunks)} vs {embeddings.shape[0]}.")

    # Validate unique IDs and exact chunk/mapping alignment before touching ChromaDB.
    chunk_by_id: dict[str, dict] = {}
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id") or "").strip()
        if not chunk_id:
            raise ValueError("A chunk is missing chunk_id; refusing cleanup.")
        if chunk_id in chunk_by_id:
            raise ValueError(f"Duplicate chunk_id in chunks.json: {chunk_id}")
        chunk_by_id[chunk_id] = chunk

    mapping_by_index: dict[int, dict] = {}
    mapping_ids = []
    for item in mapping:
        try:
            idx = int(item["vector_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid vector_index in mapping record: {item!r}") from exc
        if idx in mapping_by_index:
            raise ValueError(f"Duplicate vector_index in mapping: {idx}")
        mapping_by_index[idx] = item
        chunk_id = str(item.get("chunk_id") or "").strip()
        if not chunk_id:
            raise ValueError("A mapping entry is missing chunk_id.")
        mapping_ids.append(chunk_id)

    if set(mapping_by_index) != set(range(len(mapping))):
        raise ValueError("Mapping vector_index values must be exactly 0..N-1.")
    if len(set(mapping_ids)) != len(mapping_ids) or set(mapping_ids) != set(chunk_by_id):
        raise ValueError("Chunk IDs in chunks.json and chunk_mapping.json do not match exactly.")

    expiry_by_tender, expired_keys = build_expiry_map(chunks, now)
    print(f"Chunks before cleanup       : {len(chunks)}")
    print(f"Tenders with readable dates : {len(expiry_by_tender)}")
    print(f"Expired tenders detected    : {len(expired_keys)}")
    for key in sorted(expiry_by_tender):
        expiry = expiry_by_tender[key]
        status = "EXPIRED" if key in expired_keys else "ACTIVE"
        print(f"  [{status}] {key} — bid end: {expiry:%Y-%m-%d %H:%M:%S}")

    if not expired_keys:
        print("No expired tenders found. No data was changed.")
        return {
            "expired_tenders": [], "removed_chunks": 0,
            "remaining_chunks": len(chunks), "dry_run": dry_run, "backup_dir": None,
        }

    retained_chunks, retained_mapping, retained_rows = [], [], []
    removed_ids = set()
    for old_index in range(len(mapping)):
        item = mapping_by_index[old_index]
        chunk_id = str(item.get("chunk_id") or "").strip()
        chunk = chunk_by_id[chunk_id]
        tender_key = chunk_tender_key(chunk) or chunk_tender_key(item)
        if tender_key in expired_keys:
            removed_ids.add(chunk_id)
            continue
        retained_chunks.append(chunk)
        retained_mapping.append(dict(item))
        retained_rows.append(old_index)

    removed_count = len(chunks) - len(retained_chunks)
    if not removed_count:
        print("Expired bids were detected but no matching mapping rows were found. No data changed.")
        return {
            "expired_tenders": sorted(expired_keys), "removed_chunks": 0,
            "remaining_chunks": len(chunks), "dry_run": dry_run, "backup_dir": None,
        }

    retained_embeddings = (
        np.asarray(embeddings[retained_rows], dtype=np.float32)
        if retained_rows else np.empty((0, embeddings.shape[1]), dtype=np.float32)
    )
    for new_index, item in enumerate(retained_mapping):
        item["vector_index"] = new_index
    for new_index, chunk in enumerate(retained_chunks):
        chunk["vector_index"] = new_index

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

    collection = get_chroma_collection()
    if collection.name != "tender_chunks":
        raise RuntimeError(f"Unexpected ChromaDB collection: {collection.name!r}")

    # Require exact ID agreement; avoids deleting from the wrong/stale database.
    all_chroma_ids = set()
    total = collection.count()
    batch_size = 500
    for offset in range(0, total, batch_size):
        result = collection.get(limit=batch_size, offset=offset, include=[])
        all_chroma_ids.update(result.get("ids", []))
    source_ids = set(chunk_by_id)
    if all_chroma_ids != source_ids:
        missing_ids = source_ids - all_chroma_ids
        extra_ids = all_chroma_ids - source_ids
        raise RuntimeError(
            "ChromaDB/source chunk ID mismatch; refusing cleanup. "
            f"Missing in ChromaDB={len(missing_ids)}, extra in ChromaDB={len(extra_ids)}. "
            "Verify the configured local database and collection before retrying."
        )

    print(f"ChromaDB records before    : {total}")
    print(f"Chunks to remove           : {removed_count}")
    print(f"Chunks remaining           : {len(retained_chunks)}")
    if dry_run:
        print("DRY RUN: no files or ChromaDB records were changed.")
        return {
            "expired_tenders": sorted(expired_keys), "removed_chunks": removed_count,
            "remaining_chunks": len(retained_chunks), "dry_run": True, "backup_dir": None,
        }

    # Back up source artifacts and the exact Chroma records (including embeddings)
    # so a failed write can be rolled back without losing vector data.
    backup_dir = create_backup(paths)
    backup_records = collection.get(
        ids=sorted(removed_ids), include=["documents", "metadatas", "embeddings"]
    )
    with (backup_dir / "chroma_removed_records.json").open("w", encoding="utf-8") as handle:
        records = {
            "ids": backup_records.get("ids", []),
            "documents": backup_records.get("documents", []),
            "metadatas": backup_records.get("metadatas", []),
            "embeddings": (
                np.asarray(backup_records["embeddings"]).tolist()
                if backup_records.get("embeddings") is not None else []
            ),
        }
        json.dump(records, handle, ensure_ascii=False)

    chunks_tmp = chunks_path.with_name(chunks_path.name + ".cleanup.tmp")
    mapping_tmp = mapping_path.with_name(mapping_path.name + ".cleanup.tmp")
    embeddings_tmp = embeddings_path.with_name(embeddings_path.name + ".cleanup.tmp")
    temp_paths = [chunks_tmp, mapping_tmp, embeddings_tmp]
    deleted_from_chroma = False
    try:
        with chunks_tmp.open("w", encoding="utf-8") as handle:
            json.dump(new_chunks_root, handle, ensure_ascii=False, indent=2)
            handle.flush()
        with mapping_tmp.open("w", encoding="utf-8") as handle:
            json.dump(retained_mapping, handle, ensure_ascii=False, indent=2)
            handle.flush()
        with embeddings_tmp.open("wb") as handle:
            np.save(handle, retained_embeddings)

        # Delete the expired IDs from ChromaDB and verify the result.
        collection.delete(ids=sorted(removed_ids))
        deleted_from_chroma = True
        still_present = set()
        for offset in range(0, len(removed_ids), batch_size):
            batch = sorted(removed_ids)[offset:offset + batch_size]
            still_present.update(collection.get(ids=batch, include=[]).get("ids", []))
        if still_present:
            raise RuntimeError(f"ChromaDB still contains {len(still_present)} expired chunk IDs.")

        # Publish aligned artifacts only after Chroma deletion has been verified.
        for temp_path, destination in zip(temp_paths, paths):
            temp_path.replace(destination)

        if collection.count() != len(retained_chunks):
            raise RuntimeError(
                f"Post-cleanup count mismatch: ChromaDB={collection.count()}, "
                f"source chunks={len(retained_chunks)}."
            )
    except Exception:
        # Best-effort rollback of source files and deleted Chroma records.
        for path in paths:
            backup_file = backup_dir / path.name
            if backup_file.is_file():
                shutil.copy2(backup_file, path)
        if deleted_from_chroma and records.get("ids"):
            try:
                collection.upsert(
                    ids=records["ids"],
                    documents=records["documents"],
                    metadatas=records["metadatas"],
                    embeddings=records["embeddings"],
                )
            except Exception as rollback_exc:
                print(
                    f"CRITICAL: ChromaDB rollback failed: {rollback_exc}. "
                    f"Removed-record backup is at {backup_dir / 'chroma_removed_records.json'}",
                    file=sys.stderr,
                )
        for temp_path in temp_paths:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    print()
    print(f"Expired tenders removed    : {len(expired_keys)}")
    print(f"Chunks removed             : {removed_count}")
    print(f"Chunks remaining           : {len(retained_chunks)}")
    print(f"ChromaDB records remaining : {collection.count()}")
    print(f"Backup created             : {backup_dir}")
    print("Cleanup completed successfully.")
    return {
        "expired_tenders": sorted(expired_keys), "removed_chunks": removed_count,
        "remaining_chunks": len(retained_chunks), "dry_run": False,
        "backup_dir": str(backup_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Remove expired tenders from local ChromaDB and aligned source artifacts."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Only report expired tenders; do not change any files or ChromaDB records.",
    )
    args = parser.parse_args()
    try:
        cleanup_expired_tenders(dry_run=args.dry_run)
    except Exception as exc:
        print(f"\\nERROR: expired-tender cleanup failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
