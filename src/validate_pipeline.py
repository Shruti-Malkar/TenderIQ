"""
Pipeline validator.

Run this after chunking and again after embedding/FAISS.
It specifically checks the failure that caused the original problem:
the source PDF contains "Bid Offer Validity: 180 (Days)" but chunks.json
did not.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def find_project_root() -> Path:
    env_root = os.getenv("TENDER_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "data").exists():
            return parent
    return here.parents[2]


ROOT_DIR = find_project_root()
CHUNKS_FILE = ROOT_DIR / "data" / "processed" / "chunks" / "chunks.json"
MAPPING_FILE = ROOT_DIR / "data" / "processed" / "embeddings" / "chunk_mapping.json"


def main():
    data = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    chunks = data if isinstance(data, list) else data["chunks"]
    mapping = json.loads(MAPPING_FILE.read_text(encoding="utf-8"))

    print("=" * 80)
    print("PIPELINE VALIDATION")
    print("=" * 80)

    print("Chunks :", len(chunks))
    print("Mapping:", len(mapping))

    if len(chunks) != len(mapping):
        raise ValueError("Chunk/mapping count mismatch.")

    for i, (chunk, item) in enumerate(zip(chunks, mapping)):
        if chunk["chunk_id"] != item["chunk_id"]:
            raise ValueError(f"ID mismatch at {i}")
        if item["vector_index"] != i:
            raise ValueError(f"vector_index mismatch at {i}")

    target_bid = "GEM/2026/B/7442665"

    target_chunks = [
        c for c in chunks
        if str(c.get("bid_number", "")).upper() == target_bid
    ]

    print("\nTarget bid:", target_bid)
    print("Target chunks:", len(target_chunks))

    terms = [
        "bid offer validity",
        "180 (days)",
        "bid end date",
        "bid opening date",
        "total quantity",
        "minimum average annual turnover",
        "emd amount",
    ]

    all_text = "\n".join(
        c.get("text", "").lower()
        for c in target_chunks
    )

    for term in terms:
        hits = [
            c for c in target_chunks
            if term.lower() in c.get("text", "").lower()
        ]

        print(
            f"{term:<35} "
            f"{'FOUND' if hits else 'MISSING'}"
            f"{' -> ' + hits[0]['chunk_id'] if hits else ''}"
        )

    validity_chunks = [
        c for c in target_chunks
        if any(
            "bid offer validity" in f.get("normalized_field", "")
            or "bid validity" in f.get("normalized_field", "")
            for f in c.get("structured_fields", [])
        )
    ]

    print("\nStructured bid-validity chunks:", len(validity_chunks))

    for chunk in validity_chunks[:5]:
        print(
            "\n",
            chunk["chunk_id"],
            "| pages",
            chunk["page_start"],
            "-",
            chunk["page_end"],
        )
        print("Fields:", chunk["structured_fields"])
        print("Text:", chunk["text"][:500])


if __name__ == "__main__":
    main()
