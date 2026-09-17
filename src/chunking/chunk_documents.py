from __future__ import annotations

import copy
import json
import os
import re
import sys
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# IMPORT SETUP
# ============================================================

SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from processing.english_filter import english_only


# ============================================================
# PATHS
# ============================================================

def find_project_root() -> Path:
    env_root = os.getenv("TENDER_PROJECT_ROOT")

    if env_root:
        return Path(env_root).expanduser().resolve()

    here = Path(__file__).resolve()

    for parent in [
        here.parent,
        *here.parents,
    ]:
        if (parent / "data").exists():
            return parent

    return here.parents[2]


ROOT_DIR = find_project_root()

SECTIONS_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "sections"
    / "sections.json"
)

METADATA_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "metadata"
    / "tender_metadata.json"
)

CHUNKS_DIR = (
    ROOT_DIR
    / "data"
    / "processed"
    / "chunks"
)

EMBEDDINGS_DIR = (
    ROOT_DIR
    / "data"
    / "processed"
    / "embeddings"
)

CHUNKS_FILE = CHUNKS_DIR / "chunks.json"

MAPPING_FILE = (
    EMBEDDINGS_DIR
    / "chunk_mapping.json"
)

# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Create structure-preserving tender chunks."
)

parser.add_argument(
    "--sections",
    default=str(SECTIONS_FILE),
    help="Path to sections.json"
)

parser.add_argument(
    "--metadata",
    default=str(METADATA_FILE),
    help="Path to tender_metadata.json"
)

parser.add_argument(
    "--chunks-output",
    default=str(CHUNKS_FILE),
    help="Path where chunks.json will be saved"
)

parser.add_argument(
    "--mapping-output",
    default=str(MAPPING_FILE),
    help="Path where chunk_mapping.json will be saved"
)

args = parser.parse_args()

SECTIONS_FILE = Path(args.sections).resolve()
METADATA_FILE = Path(args.metadata).resolve()
CHUNKS_FILE = Path(args.chunks_output).resolve()
MAPPING_FILE = Path(args.mapping_output).resolve()


# ============================================================
# CHUNK CONFIGURATION
# ============================================================

TARGET_WORDS = 180
MAX_WORDS = 240

# Keep one source item overlap.
OVERLAP_ITEMS = 1


# ============================================================
# HINDI / DEVANAGARI
# ============================================================

DEVANAGARI_RE = re.compile(
    r"[\u0900-\u097F\uA8E0-\uA8FF]"
)


def contains_hindi(text: str) -> bool:
    return bool(
        DEVANAGARI_RE.search(
            text or ""
        )
    )


# ============================================================
# OCR NOISE CLEANING
# ============================================================

def remove_ocr_decoration(text: str) -> str:
    """
    Remove obvious OCR decoration/noise while preserving
    meaningful tender punctuation.

    IMPORTANT:
    We do NOT globally remove characters such as:
        /
        %
        :
        -
        (
        )

    because they can be legitimate tender data.

    Examples that must remain valid:

        GEM/2026/B/7442665
        24-06-2026 15:00:00
        180 (Days)
        50%
        A/B
    """

    if not text:
        return ""

    # --------------------------------------------------------
    # Remove repeated isolated OCR marks at the beginning
    # of a field.
    #
    # Examples:
    #
    #   / /Bid End Date/Time
    #   ( ) /Bid Offer Validity
    #   / ! /Ministry/State Name
    #
    # becomes approximately:
    #
    #   Bid End Date/Time
    #   Bid Offer Validity
    #   Ministry/State Name
    # --------------------------------------------------------

    text = re.sub(
        r"(?m)^[\s/\\|(){}\[\]!@#$%^&*_=+~`.,;:'\"?-]+(?=[A-Za-z])",
        "",
        text,
    )

    # --------------------------------------------------------
    # Remove repeated OCR decorations immediately before
    # a slash-delimited field name.
    #
    # Example:
    #
    #   / ! /Ministry/State Name
    #
    # -> Ministry/State Name
    # --------------------------------------------------------

    text = re.sub(
        r"(?<![A-Za-z0-9])"
        r"[\s/\\|(){}\[\]!@#$%^&*_=+~`.,;:'\"?-]{1,15}"
        r"/(?=[A-Za-z][A-Za-z /&-]{1,80}\s*\|)",
        "",
        text,
    )

    # --------------------------------------------------------
    # Remove isolated OCR symbol groups that occur between
    # normal words.
    #
    # We deliberately require several non-alphanumeric symbols
    # together so legitimate punctuation is not destroyed.
    # --------------------------------------------------------

    text = re.sub(
        r"(?<=\s)"
        r"(?:[^\w\s]|_){3,}"
        r"(?=\s)",
        " ",
        text,
    )

    # --------------------------------------------------------
    # Remove OCR garbage immediately before known labels.
    # This is conservative and only targets label-like text.
    # --------------------------------------------------------

    known_labels = [
        "Bid End Date/Time",
        "Bid Opening Date/Time",
        "Bid Offer Validity",
        "Ministry/State Name",
        "Department Name",
        "Organisation Name",
        "Office Name",
        "Total Quantity",
        "Item Category",
        "Similar Category",
        "Contract Period",
        "Bid Number",
        "Type of Bid",
        "Document required from seller",
        "Bid to RA enabled",
        "Number of days for which Bid would be auto-extended",
        "Number of Auto Extension count",
    ]

    for label in known_labels:
        escaped = re.escape(label)

        text = re.sub(
            rf"(?<![A-Za-z0-9])"
            rf"(?:[^\w\s]|_|\s){{1,20}}"
            rf"(?={escaped}\b)",
            "",
            text,
            flags=re.IGNORECASE,
        )

    # --------------------------------------------------------
    # Clean repeated spaces.
    # --------------------------------------------------------

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    # --------------------------------------------------------
    # Clean excessive blank lines.
    # --------------------------------------------------------

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text)

    # --------------------------------------------------------
    # English-only filtering.
    # --------------------------------------------------------

    text = english_only(text)

    # --------------------------------------------------------
    # Remove null/control characters.
    # --------------------------------------------------------

    text = text.replace(
        "\x00",
        " ",
    )

    text = re.sub(
        r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]",
        " ",
        text,
    )

    # --------------------------------------------------------
    # Normalize non-breaking spaces.
    # --------------------------------------------------------

    text = text.replace(
        "\u00A0",
        " ",
    )

    # --------------------------------------------------------
    # OCR cleanup.
    # --------------------------------------------------------

    text = remove_ocr_decoration(
        text
    )

    # --------------------------------------------------------
    # Final whitespace cleanup.
    # --------------------------------------------------------

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


# ============================================================
# WORD COUNT
# ============================================================

def word_count(text: str) -> int:
    return len(
        text.split()
    )


# ============================================================
# PAGE
# ============================================================

def get_page(
    item: Dict
) -> Optional[int]:

    for key in (
        "page_no",
        "page",
        "page_number",
        "page_start",
    ):

        value = item.get(key)

        if value is not None:

            try:
                return int(value)

            except (
                ValueError,
                TypeError,
            ):
                pass

    return None


# ============================================================
# FIELD NORMALIZATION
# ============================================================

def normalize_field_name(
    value: str
) -> str:

    value = clean_text(
        value
    ).lower()

    value = re.sub(
        r"[^a-z0-9]+",
        " ",
        value,
    )

    return re.sub(
        r"\s+",
        " ",
        value,
    ).strip()


# ============================================================
# FIELD / VALUE PARSING
# ============================================================

def parse_field_value(
    text: str,
    cells: Optional[List[str]] = None,
):
    """
    Extract field/value metadata without removing evidence
    from the original chunk text.
    """

    text = clean_text(text)

    # --------------------------------------------------------
    # Table cells
    # --------------------------------------------------------

    if cells:

        clean_cells = [
            clean_text(c)
            for c in cells
            if clean_text(c)
        ]

        if len(clean_cells) >= 2:

            field = clean_cells[0]

            value = " | ".join(
                clean_cells[1:]
            )

            if field and value:
                return {
                    "field": field,
                    "value": value,
                }

    # --------------------------------------------------------
    # Pipe separated field/value
    # --------------------------------------------------------

    if "|" in text:

        parts = [
            clean_text(x)
            for x in text.split("|")
            if clean_text(x)
        ]

        if len(parts) >= 2:

            return {
                "field": parts[0],
                "value": " | ".join(
                    parts[1:]
                ),
            }

    # --------------------------------------------------------
    # Colon separated field/value
    # --------------------------------------------------------

    if ":" in text:

        left, right = text.split(
            ":",
            1,
        )

        left = clean_text(left)
        right = clean_text(right)

        if (
            left
            and right
            and len(left.split()) <= 20
        ):
            return {
                "field": left,
                "value": right,
            }

    return None


# ============================================================
# ITEM NORMALIZATION
# ============================================================

def normalize_item(
    item: Dict
) -> Dict:

    result = copy.deepcopy(
        item
    )

    result["text"] = clean_text(
        result.get(
            "text",
            "",
        )
    )

    if (
        "cells" in result
        and isinstance(
            result["cells"],
            list,
        )
    ):

        result["cells"] = [
            clean_text(c)
            for c in result["cells"]
            if clean_text(c)
        ]

    return result


# ============================================================
# LONG ITEM SPLITTING
# ============================================================

def split_long_item(
    item: Dict
) -> List[Dict]:

    text = item["text"]

    if word_count(text) <= MAX_WORDS:
        return [item]

    # --------------------------------------------------------
    # Table rows remain atomic.
    # --------------------------------------------------------

    if str(
        item.get("type", "")
    ).lower() in {
        "table_row",
        "tablerow",
    }:
        return [item]

    # --------------------------------------------------------
    # Sentence split.
    # --------------------------------------------------------

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text,
    )

    parts = []

    current = []
    current_words = 0

    for sentence in sentences:

        sentence = clean_text(
            sentence
        )

        if not sentence:
            continue

        n = word_count(
            sentence
        )

        # ----------------------------------------------------
        # One sentence exceeds MAX_WORDS.
        # ----------------------------------------------------

        if n > MAX_WORDS:

            if current:

                parts.append(
                    " ".join(current)
                )

                current = []
                current_words = 0

            words = sentence.split()

            for i in range(
                0,
                len(words),
                MAX_WORDS,
            ):

                parts.append(
                    " ".join(
                        words[
                            i:i + MAX_WORDS
                        ]
                    )
                )

            continue

        # ----------------------------------------------------
        # Current chunk would become too large.
        # ----------------------------------------------------

        if (
            current
            and current_words + n > MAX_WORDS
        ):

            parts.append(
                " ".join(current)
            )

            current = []
            current_words = 0

        current.append(
            sentence
        )

        current_words += n

    if current:

        parts.append(
            " ".join(current)
        )

    output = []

    for index, part in enumerate(parts):

        new_item = copy.deepcopy(
            item
        )

        new_item["text"] = part

        new_item["split_part"] = index

        new_item["split_source"] = True

        output.append(
            new_item
        )

    return output


# ============================================================
# PREPARE ITEMS
# ============================================================

def prepare_items(
    content: List[Dict]
) -> List[Dict]:

    items = []

    for item in content:

        if not isinstance(
            item,
            dict,
        ):
            continue

        normalized = normalize_item(
            item
        )

        if not normalized["text"]:
            continue

        items.extend(
            split_long_item(
                normalized
            )
        )

    return items


# ============================================================
# MAKE CHUNKS
# ============================================================

def make_chunks(
    items: List[Dict]
) -> List[
    Tuple[
        List[Dict],
        int,
        int,
    ]
]:

    if not items:
        return []

    results = []

    start = 0

    while start < len(items):

        current: List[Dict] = []

        current_words = 0

        end = start

        while end < len(items):

            item = items[end]

            n = word_count(
                item.get(
                    "text",
                    "",
                )
            )

            # ------------------------------------------------
            # Do not exceed MAX_WORDS.
            # ------------------------------------------------

            if (
                current
                and current_words + n > MAX_WORDS
            ):
                break

            current.append(
                item
            )

            current_words += n

            end += 1

            if current_words >= TARGET_WORDS:
                break

        if not current:

            current = [
                items[start]
            ]

            end = start + 1

        results.append(
            (
                current,
                start,
                end,
            )
        )

        if end >= len(items):
            break

        # ----------------------------------------------------
        # One-item overlap.
        # ----------------------------------------------------

        overlap_start = max(
            start + 1,
            end - OVERLAP_ITEMS,
        )

        start = overlap_start

    return results


# ============================================================
# CHUNK TEXT
# ============================================================

def chunk_text_from_items(
    items: List[Dict]
) -> str:

    texts = [
        clean_text(
            x.get(
                "text",
                "",
            )
        )
        for x in items
    ]

    return "\n".join(
        x
        for x in texts
        if x
    )


# ============================================================
# PAGE RANGE
# ============================================================

def page_range(
    items: List[Dict]
) -> Tuple[
    Optional[int],
    Optional[int],
]:

    pages = []

    for item in items:

        page = get_page(
            item
        )

        if page is not None:
            pages.append(page)

        page_end = item.get(
            "page_end"
        )

        if page_end is not None:

            try:
                pages.append(
                    int(page_end)
                )

            except (
                ValueError,
                TypeError,
            ):
                pass

    if not pages:
        return None, None

    return (
        min(pages),
        max(pages),
    )


# ============================================================
# STRUCTURED FIELD VALUE QUALITY
# ============================================================

def is_meaningful_field_value(value: str) -> bool:
    """
    Return True only for meaningful structured values.

    Ignore OCR/redaction-only placeholders such as:
        ***********
        #######
        .....
        -----
        |||||

    Keep real tender values such as:
        180 (Days)
        7
        Yes
        24-06-2026 15:00:00
        GEM/2026/B/7442665
    """
    value = clean_text(value)

    if not value:
        return False

    # Pure placeholder / punctuation-only values.
    if re.fullmatch(r"[\W_]+", value, flags=re.UNICODE):
        return False

    # Common OCR/redaction placeholders.
    if re.fullmatch(r"[*#._\-+=~^|\\/]{3,}", value):
        return False

    # Require at least one alphanumeric character.
    if not any(ch.isalnum() for ch in value):
        return False

    return True


# ============================================================
# STRUCTURED FIELDS
# ============================================================

def extract_structured_fields(
    items: List[Dict]
) -> List[Dict]:

    fields = []

    for item in items:

        parsed = parse_field_value(
            item.get(
                "text",
                "",
            ),
            item.get(
                "cells"
            ),
        )

        if not parsed:
            continue

        field = clean_text(
            parsed["field"]
        )

        value = clean_text(
            parsed["value"]
        )

        if not field:
            continue

        # Do not create structured metadata from OCR/redaction
        # placeholders such as ***********.
        if not is_meaningful_field_value(value):
            continue

        fields.append(
            {
                "field": field,
                "normalized_field":
                    normalize_field_name(
                        field
                    ),
                "value": value,
            }
        )

    # --------------------------------------------------------
    # Exact deduplication.
    # --------------------------------------------------------

    seen = set()

    unique = []

    for field in fields:

        key = (
            field[
                "normalized_field"
            ],
            field[
                "value"
            ].lower(),
        )

        if key in seen:
            continue

        seen.add(key)

        unique.append(
            field
        )

    return unique


# ============================================================
# EMBEDDING TEXT
# ============================================================

def build_embedding_text(
    section_title: str,
    subsection_title: Optional[str],
    text: str,
) -> str:

    parts = []

    if section_title:

        parts.append(
            f"Section: "
            f"{clean_text(section_title)}"
        )

    if subsection_title:

        parts.append(
            f"Subsection: "
            f"{clean_text(subsection_title)}"
        )

    cleaned_text = clean_text(
        text
    )

    if cleaned_text:
        parts.append(
            cleaned_text
        )

    return "\n".join(
        x
        for x in parts
        if x
    )


# ============================================================
# JSON
# ============================================================

def load_json(
    path: Path
):

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


# ============================================================
# METADATA CLEANING
# ============================================================

def clean_metadata(
    value
):

    if isinstance(
        value,
        str,
    ):

        return clean_text(
            value
        )

    if isinstance(
        value,
        list,
    ):

        result = []

        for item in value:

            cleaned = clean_metadata(
                item
            )

            if cleaned not in (
                "",
                None,
                [],
                {},
            ):

                result.append(
                    cleaned
                )

        return result

    if isinstance(
        value,
        dict,
    ):

        result = {}

        for key, val in value.items():

            cleaned_key = clean_text(
                key
            )

            cleaned_value = (
                clean_metadata(
                    val
                )
            )

            if cleaned_key:

                result[
                    cleaned_key
                ] = cleaned_value

        return result

    return value


# ============================================================
# METADATA INDEX
# ============================================================

def build_metadata_index(
    data: Any
) -> Dict[str, Dict]:

    index = {}

    def add(
        tender
    ):

        if not isinstance(
            tender,
            dict,
        ):
            return

        tender_id = tender.get(
            "tender_id"
        )

        bid_number = tender.get(
            "bid_number"
        )

        tender = clean_metadata(
            tender
        )

        if tender_id:

            index[
                str(tender_id)
            ] = tender

        if bid_number:

            index[
                str(
                    bid_number
                ).upper()
            ] = tender

    if isinstance(
        data,
        list,
    ):

        for tender in data:
            add(tender)

    elif isinstance(
        data,
        dict,
    ):

        tenders = data.get(
            "tenders"
        )

        if isinstance(
            tenders,
            list,
        ):

            for tender in tenders:
                add(tender)

        for key, value in data.items():

            if isinstance(
                value,
                dict,
            ):

                if (
                    str(key).startswith(
                        "tender_"
                    )
                    or "bid_number"
                    in value
                ):

                    add(value)

    return index


# ============================================================
# CREATE CHUNKS
# ============================================================

def create_chunks(
    sections_data: Dict,
    metadata_index: Dict[str, Dict],
):

    final_chunks = []

    mapping = []

    vector_index = 0

    for tender in sections_data.get(
        "tenders",
        [],
    ):

        tender_id = tender.get(
            "tender_id"
        )

        bid_number = tender.get(
            "bid_number"
        )

        tender_metadata = (
            metadata_index.get(
                tender_id
            )
            or metadata_index.get(
                str(
                    bid_number
                ).upper()
                if bid_number
                else ""
            )
            or {}
        )

        for section in tender.get(
            "sections",
            [],
        ):

            section_id = section.get(
                "section_id"
            )

            section_title = clean_text(
                section.get(
                    "title"
                )
                or section.get(
                    "section_title"
                )
                or section.get(
                    "name"
                )
                or "General"
            )

            units = [
                {
                    "subsection_id": None,
                    "subsection_title": None,
                    "content":
                        section.get(
                            "content",
                            [],
                        ),
                }
            ]

            for subsection in section.get(
                "subsections",
                [],
            ):

                units.append(
                    {
                        "subsection_id":
                            subsection.get(
                                "subsection_id"
                            ),
                        "subsection_title":
                            clean_text(
                                subsection.get(
                                    "title"
                                )
                                or subsection.get(
                                    "subsection_title"
                                )
                                or subsection.get(
                                    "name"
                                )
                                or ""
                            ),
                        "content":
                            subsection.get(
                                "content",
                                [],
                            ),
                    }
                )

            for unit in units:

                items = prepare_items(
                    unit["content"]
                )

                if not items:
                    continue

                chunks_for_unit = make_chunks(
                    items
                )

                for (
                    chunk_items,
                    _,
                    _,
                ) in chunks_for_unit:

                    text = (
                        chunk_text_from_items(
                            chunk_items
                        )
                    )

                    if not text:
                        continue

                    fields = (
                        extract_structured_fields(
                            chunk_items
                        )
                    )

                    page_start, page_end = (
                        page_range(
                            chunk_items
                        )
                    )

                    chunk_id = (
                        f"{tender_id}_"
                        f"{section_id}_"
                        f"chunk_"
                        f"{vector_index:05d}"
                    )

                    metadata = copy.deepcopy(
                        tender_metadata
                    )

                    if isinstance(
                        metadata,
                        dict,
                    ):

                        metadata.pop(
                            "tender_id",
                            None,
                        )

                        metadata.pop(
                            "bid_number",
                            None,
                        )

                    metadata[
                        "structured_fields"
                    ] = fields

                    embedding_text = (
                        build_embedding_text(
                            section_title,
                            unit[
                                "subsection_title"
                            ],
                            text,
                        )
                    )

                    # ------------------------------------------------
                    # Final safety check.
                    # ------------------------------------------------

                    if contains_hindi(
                        text
                    ):
                        raise ValueError(
                            f"Hindi text remains "
                            f"before chunk creation: "
                            f"{chunk_id}"
                        )

                    if contains_hindi(
                        embedding_text
                    ):
                        raise ValueError(
                            f"Hindi text remains "
                            f"in embedding text: "
                            f"{chunk_id}"
                        )

                    chunk = {

                        "chunk_id":
                            chunk_id,

                        "vector_index":
                            vector_index,

                        "tender_id":
                            tender_id,

                        "bid_number":
                            bid_number,

                        "section_id":
                            section_id,

                        "section_title":
                            section_title,

                        "subsection_id":
                            unit[
                                "subsection_id"
                            ],

                        "subsection_title":
                            unit[
                                "subsection_title"
                            ] or None,

                        "page_start":
                            page_start,

                        "page_end":
                            page_end,

                        "text":
                            text,

                        "embedding_text":
                            embedding_text,

                        "word_count":
                            word_count(text),

                        "structured_fields":
                            fields,

                        "source_items": [

                            {
                                "type":
                                    item.get(
                                        "type"
                                    ),

                                "text":
                                    clean_text(
                                        item.get(
                                            "text",
                                            "",
                                        )
                                    ),

                                "page_no":
                                    get_page(
                                        item
                                    ),

                                "table_index":
                                    item.get(
                                        "table_index"
                                    ),

                                "row_index":
                                    item.get(
                                        "row_index"
                                    ),
                            }

                            for item
                            in chunk_items
                        ],

                        "metadata":
                            metadata,

                        "source": {

                            "document":
                                bid_number,

                            "section":
                                section_title,

                            "subsection":
                                unit[
                                    "subsection_title"
                                ] or None,

                            "page_start":
                                page_start,

                            "page_end":
                                page_end,
                        },
                    }

                    final_chunks.append(
                        chunk
                    )

                    mapping.append(
                        {
                            "vector_index":
                                vector_index,

                            "chunk_id":
                                chunk_id,

                            "tender_id":
                                tender_id,

                            "bid_number":
                                bid_number,

                            "section_id":
                                section_id,

                            "section_title":
                                section_title,

                            "subsection_id":
                                unit[
                                    "subsection_id"
                                ],

                            "subsection_title":
                                unit[
                                    "subsection_title"
                                ] or None,

                            "page_start":
                                page_start,

                            "page_end":
                                page_end,
                        }
                    )

                    vector_index += 1

    return (
        final_chunks,
        mapping,
    )


# ============================================================
# VALIDATION
# ============================================================

def validate(
    chunks,
    mapping,
):
    """
    Validate chunk integrity before writing chunks.json.

    Duplicate embedding text is NOT treated as an error.

    The same tender clause can legitimately occur in multiple
    chunks/tenders. Retrieval must use metadata such as:

        tender_id
        bid_number
        page
        section

    to distinguish them.
    """

    if not chunks:
        raise ValueError(
            "No chunks generated."
        )

    if len(chunks) != len(mapping):

        raise ValueError(
            "Chunk/mapping mismatch: "
            f"{len(chunks)} != "
            f"{len(mapping)}"
        )

    ids = set()

    embedding_texts = set()

    duplicate_embedding_count = 0

    # ========================================================
    # MAIN VALIDATION LOOP
    # ========================================================

    for i, (
        chunk,
        map_item,
    ) in enumerate(
        zip(
            chunks,
            mapping,
        )
    ):

        # ----------------------------------------------------
        # Vector index
        # ----------------------------------------------------

        if chunk[
            "vector_index"
        ] != i:

            raise ValueError(
                f"Bad chunk vector index "
                f"at {i}"
            )

        if map_item[
            "vector_index"
        ] != i:

            raise ValueError(
                f"Bad mapping vector index "
                f"at {i}"
            )

        # ----------------------------------------------------
        # Chunk ID
        # ----------------------------------------------------

        if (
            chunk["chunk_id"]
            != map_item["chunk_id"]
        ):

            raise ValueError(
                f"Chunk/mapping ID mismatch "
                f"at {i}"
            )

        if (
            chunk["chunk_id"]
            in ids
        ):

            raise ValueError(
                "Duplicate chunk ID: "
                f"{chunk['chunk_id']}"
            )

        ids.add(
            chunk["chunk_id"]
        )

        # ----------------------------------------------------
        # Empty text
        # ----------------------------------------------------

        if not chunk[
            "text"
        ].strip():

            raise ValueError(
                "Empty chunk text: "
                f"{chunk['chunk_id']}"
            )

        # ----------------------------------------------------
        # Maximum size
        # ----------------------------------------------------

        if (
            chunk["word_count"]
            > MAX_WORDS
            and not any(
                str(
                    item.get(
                        "type",
                        "",
                    )
                ).lower()
                in {
                    "table_row",
                    "tablerow",
                }
                for item
                in chunk[
                    "source_items"
                ]
            )
        ):

            raise ValueError(
                "Chunk exceeds "
                "MAX_WORDS: "
                f"{chunk['chunk_id']} = "
                f"{chunk['word_count']}"
            )

        # ----------------------------------------------------
        # Page range
        # ----------------------------------------------------

        if (
            chunk["page_start"]
            is not None
            and
            chunk["page_end"]
            is not None
            and
            chunk["page_start"]
            > chunk["page_end"]
        ):

            raise ValueError(
                "Invalid page range: "
                f"{chunk['chunk_id']}"
            )

        # ----------------------------------------------------
        # Hindi validation
        # ----------------------------------------------------

        if contains_hindi(
            chunk["text"]
        ):

            raise ValueError(
                "Hindi text remains in "
                f"{chunk['chunk_id']}"
            )

        if contains_hindi(
            chunk["embedding_text"]
        ):

            raise ValueError(
                "Hindi text remains in "
                "embedding text "
                f"{chunk['chunk_id']}"
            )

        # ----------------------------------------------------
        # Duplicate embedding text
        # ----------------------------------------------------

        embedding_key = (
            chunk[
                "embedding_text"
            ]
            .strip()
        )

        if embedding_key in embedding_texts:

            duplicate_embedding_count += 1

        else:

            embedding_texts.add(
                embedding_key
            )

        # ----------------------------------------------------
        # Structured field validation
        # ----------------------------------------------------

        source_text = clean_text(
            chunk["text"]
        ).lower()

        # Normalize whitespace and harmless OCR punctuation
        # for evidence comparison only.
        source_search_text = re.sub(
            r"[^a-z0-9]+",
            " ",
            source_text,
        ).strip()

        for field in chunk.get(
            "structured_fields",
            [],
        ):

            field_name = clean_text(
                field.get(
                    "field",
                    "",
                )
            ).lower()

            field_value = clean_text(
                field.get(
                    "value",
                    "",
                )
            ).lower()

            field_search = re.sub(
                r"[^a-z0-9]+",
                " ",
                field_name,
            ).strip()

            value_search = re.sub(
                r"[^a-z0-9]+",
                " ",
                field_value,
            ).strip()

            if (
                field_search
                and field_search
                not in source_search_text
            ):

                raise ValueError(
                    "Structured field is "
                    "missing from source text: "
                    f"{chunk['chunk_id']} "
                    f"-> {field_name}"
                )

            if (
                value_search
                and value_search
                not in source_search_text
            ):

                raise ValueError(
                    "Structured value is "
                    "missing from source text: "
                    f"{chunk['chunk_id']} "
                    f"-> {field_value}"
                )


    # ========================================================
    # DUPLICATE WARNING
    #
    # IMPORTANT:
    # This is intentionally OUTSIDE the loop.
    # ========================================================

    if duplicate_embedding_count > 0:

        print(
            "WARNING:",
            duplicate_embedding_count,
            "duplicate embedding-text "
            "occurrence(s) found.",
        )

        print(
            "Duplicate texts were kept "
            "because they may belong to "
            "different tenders/pages."
        )

    else:

        print(
            "Duplicate embedding texts: 0"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "FINAL STRUCTURE-PRESERVING "
        "TENDER CHUNKING"
    )

    print(
        "=" * 80
    )

    # --------------------------------------------------------
    # Load sections.
    # --------------------------------------------------------

    sections_data = load_json(
        SECTIONS_FILE
    )

    # --------------------------------------------------------
    # Load metadata if available.
    # --------------------------------------------------------

    if METADATA_FILE.exists():

        metadata_index = (
            build_metadata_index(
                load_json(
                    METADATA_FILE
                )
            )
        )

    else:

        metadata_index = {}

    # --------------------------------------------------------
    # Create chunks.
    # --------------------------------------------------------

    chunks, mapping = (
        create_chunks(
            sections_data,
            metadata_index,
        )
    )

    # --------------------------------------------------------
    # Validate.
    # --------------------------------------------------------

    validate(
        chunks,
        mapping,
    )

    # ============================================================
    # CREATE OUTPUT DIRECTORIES
    # ============================================================

    CHUNKS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    MAPPING_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Output object.
    # --------------------------------------------------------

    output = {

        "pipeline_stage":
            "english_only_structure_preserving_chunking",

        "chunking_method":
            "item_aware_section_subsection_chunking",

        "language":
            "English",

        "hindi_removed":
            True,

        "target_words":
            TARGET_WORDS,

        "max_words":
            MAX_WORDS,

        "overlap_items":
            OVERLAP_ITEMS,

        "total_chunks":
            len(chunks),

        "chunks":
            chunks,
    }

    # --------------------------------------------------------
    # Save chunks.
    # --------------------------------------------------------

    with CHUNKS_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # Save mapping.
    # --------------------------------------------------------

    with MAPPING_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            mapping,
            f,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # Final statistics.
    # --------------------------------------------------------

    print()

    print(
        "Chunks:",
        len(chunks),
    )

    print(
        "Mapping:",
        len(mapping),
    )

    print(
        "Hindi removed: YES"
    )

    print(
        "Max narrative chunk:",
        max(
            c["word_count"]
            for c in chunks
        ),
    )

    print()

    print(
        "Saved:",
        CHUNKS_FILE,
    )

    print(
        "Saved:",
        MAPPING_FILE,
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()