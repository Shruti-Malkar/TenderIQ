"""
TENDER HYBRID RETRIEVER

Purpose:
    Hybrid retrieval for tender-document QA.

Strategy:
    1. Detect query type
    2. Detect GEM bid number
    3. Load chunks
    4. Extract structured fields
    5. Perform exact field retrieval
    6. Perform targeted keyword retrieval
    7. Perform semantic retrieval when useful
    8. Apply bid-aware filtering
    9. Apply query-specific scoring
    10. Remove duplicates
    11. Return clean ranked evidence

Expected files:

    data/processed/chunks/chunks.json
    data/processed/embeddings/embeddings.npy
    data/processed/embeddings/chunk_mapping.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ============================================================================
# PATHS
# ============================================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

CHUNKS_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "chunks"
    / "chunks.json"
)

EMBEDDINGS_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "embeddings"
    / "embeddings.npy"
)

MAPPING_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "embeddings"
    / "chunk_mapping.json"
)


# ============================================================================
# CONFIGURATION
# ============================================================================

FINAL_TOP_K = 8
SEMANTIC_TOP_K = 30

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# For very specific field questions we do not need semantic retrieval
EXACT_QUERY_TYPES = {
    "emd",
    "bid_validity",
    "bid_opening",
    "bid_end",
    "total_quantity",
    "bid_type",
    "auto_extension_count",
    "technical_clarification",
}

BROAD_QUERY_TYPES = {
    "eligibility",
    "documents_required",
    "purchase_preference",
    "allowed_suppliers",
    "emd_exemption",
}


# ============================================================================
# GLOBAL CACHE
# ============================================================================

_CHUNKS: Optional[List[Dict[str, Any]]] = None
_EMBEDDINGS: Optional[np.ndarray] = None
_MAPPING: Optional[Any] = None
_MODEL: Any = None


# ============================================================================
# TEXT NORMALIZATION
# ============================================================================

def normalize_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text)

    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = text.replace("\t", " ")

    text = re.sub(r"\s+", " ", text)

    return text.strip().lower()


def compact_text(text: Any) -> str:
    text = normalize_text(text)

    text = re.sub(
        r"[^a-z0-9%./:+()\- ]+",
        " ",
        text,
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize(text: Any) -> List[str]:
    text = compact_text(text)

    if not text:
        return []

    return re.findall(r"[a-z0-9]+", text)


def safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        return float(value)
    except Exception:
        return default


# ============================================================================
# BID NUMBER
# ============================================================================

BID_PATTERN = re.compile(
    r"\bGEM/\d{4}/B/\d+\b",
    re.IGNORECASE,
)


def extract_bid_number(
    question: str,
) -> Optional[str]:

    match = BID_PATTERN.search(question or "")

    if not match:
        return None

    return match.group(0).upper()


# ============================================================================
# QUERY TYPE
# ============================================================================

def detect_query_type(
    question: str,
) -> Optional[str]:

    q = normalize_text(question)

    # ------------------------------------------------------------
    # EMD EXEMPTION
    # ------------------------------------------------------------

    if (
        ("emd" in q or "earnest money" in q)
        and (
            "exemption" in q
            or "exempt" in q
            or "waiver" in q
        )
    ):
        return "emd_exemption"

    # ------------------------------------------------------------
    # EMD AMOUNT
    # ------------------------------------------------------------

    if (
        ("emd" in q or "earnest money" in q)
        and (
            "amount" in q
            or "how much" in q
            or "value" in q
        )
    ):
        return "emd"

    # ------------------------------------------------------------
    # BID VALIDITY
    # ------------------------------------------------------------

    if (
        "bid validity" in q
        or "offer validity" in q
        or "validity" in q
        or "valid for how many days" in q
    ):
        return "bid_validity"

    # ------------------------------------------------------------
    # BID OPENING
    # ------------------------------------------------------------

    if (
        "bid opening" in q
        or "opening date" in q
        or "opening time" in q
        or "when will the bid open" in q
    ):
        return "bid_opening"

    # ------------------------------------------------------------
    # BID END
    # ------------------------------------------------------------

    if (
        "bid end" in q
        or "submission deadline" in q
        or "last date" in q
        or "closing date" in q
    ):
        return "bid_end"

    # ------------------------------------------------------------
    # TOTAL QUANTITY
    # ------------------------------------------------------------

    if (
        "total quantity" in q
        or (
            "quantity" in q
            and (
                "total" in q
                or "how many" in q
            )
        )
    ):
        return "total_quantity"

    # ------------------------------------------------------------
    # BID TYPE
    # ------------------------------------------------------------

    if (
        "type of bid" in q
        or "bid type" in q
        or "what type of bid" in q
    ):
        return "bid_type"

    # ------------------------------------------------------------
    # AUTO EXTENSION
    # ------------------------------------------------------------

    if (
        "auto extension" in q
        or "automatic bid extension" in q
        or "extension count" in q
        or "auto extended" in q
    ):
        return "auto_extension_count"

    # ------------------------------------------------------------
    # TECHNICAL CLARIFICATION
    # ------------------------------------------------------------

    if (
        "technical clarification" in q
        or "technical clarifications" in q
        or "clarification time" in q
        or "clarification period" in q
    ):
        return "technical_clarification"

    # ------------------------------------------------------------
    # PURCHASE PREFERENCE
    # ------------------------------------------------------------

    if (
        "purchase preference" in q
        or "mii" in q
        or "make in india" in q
        or "local content" in q
        or "local supplier preference" in q
    ):
        return "purchase_preference"

    # ------------------------------------------------------------
    # ALLOWED SUPPLIERS
    # ------------------------------------------------------------

    if (
        "allowed suppliers" in q
        or "suppliers are allowed" in q
        or "who can participate" in q
        or "who is allowed to participate" in q
        or "which suppliers" in q
        or "eligible suppliers" in q
        or "eligible to bid" in q
        or "allowed to bid" in q
    ):
        return "allowed_suppliers"

    # ------------------------------------------------------------
    # SELLER DOCUMENTS
    # ------------------------------------------------------------

    if (
        "documents required" in q
        or "required documents" in q
        or "documents are required" in q
        or "document required from seller" in q
        or "seller documents" in q
    ):
        return "documents_required"

    # ------------------------------------------------------------
    # ELIGIBILITY
    # ------------------------------------------------------------

    if (
        "eligibility" in q
        or "eligibility criteria" in q
        or "eligible bidder" in q
        or "qualification criteria" in q
        or "qualification requirement" in q
    ):
        return "eligibility"

    return None


# ============================================================================
# QUERY CONFIGURATION
# ============================================================================

FIELD_PATTERNS: Dict[str, List[str]] = {

    "emd": [
        "emd amount",
    ],

    "bid_validity": [
        "bid offer validity",
    ],

    "bid_opening": [
        "bid opening date/time",
        "bid opening date",
        "bid opening time",
    ],

    "bid_end": [
        "bid end date/time",
        "bid end date",
    ],

    "total_quantity": [
        "total quantity",
    ],

    "bid_type": [
        "type of bid",
    ],

    "auto_extension_count": [
        "number of auto extension count",
    ],

    "technical_clarification": [
        "time allowed for technical clarifications during technical evaluation",
    ],

    "purchase_preference": [
        "purchase preference to mii sellers",
        "maximum percentage of bid quantity for mii purchase preference",
        "allow participation only from class",
    ],
}


QUERY_TERMS: Dict[str, List[str]] = {

    "emd": [
        "emd amount",
        "emd detail",
        "emd",
    ],

    "emd_exemption": [
        "emd exemption",
        "bidder seeking emd exemption",
        "supporting document",
        "relevant category",
        "manufacturers for goods",
        "service providers for services",
        "traders are excluded",
    ],

    "bid_validity": [
        "bid offer validity",
        "bid validity",
    ],

    "bid_opening": [
        "bid opening date/time",
        "bid opening date",
        "bid opening time",
    ],

    "bid_end": [
        "bid end date/time",
        "bid end date",
    ],

    "total_quantity": [
        "total quantity",
    ],

    "bid_type": [
        "type of bid",
        "two packet bid",
    ],

    "auto_extension_count": [
        "number of auto extension count",
        "auto extension count",
    ],

    "technical_clarification": [
        "time allowed for technical clarifications",
        "technical clarifications during technical evaluation",
    ],

    "purchase_preference": [
        "purchase preference",
        "mii sellers",
        "make in india",
        "local supplier",
        "local suppliers",
        "local content",
        "class 1 local supplier",
        "class 2 local supplier",
        "class-i",
        "class-ii",
    ],

    "allowed_suppliers": [
        "allow participation",
        "allowed to participate",
        "eligible to bid",
        "class 1 local supplier",
        "class 2 local supplier",
        "class-i",
        "class-ii",
        "local suppliers",
    ],

    "documents_required": [
        "document required from seller",
        "experience criteria",
        "bidder turnover",
        "certificate requested in atc",
        "additional doc",
        "compliance of boq specification",
        "supporting document",
    ],

    "eligibility": [
        "experience criteria",
        "past project experience",
        "bidder turnover",
        "turnover",
        "financial criteria",
        "bis licence",
        "type test certificate",
        "approval certificates",
        "iso 9001",
        "net worth",
        "ipv6",
        "material test certificate",
        "performance certificate",
    ],
}


QUERY_PHRASES: Dict[str, List[str]] = {

    "emd_exemption": [
        "emd exemption",
        "bidder seeking emd exemption",
        "supporting document for the relevant category",
        "manufacturers for goods",
        "service providers for services",
        "traders are excluded",
    ],

    "purchase_preference": [
        "purchase preference to mii sellers",
        "maximum percentage of bid quantity for mii purchase preference",
        "purchase preference",
        "mii sellers",
        "allow participation only from class",
        "class 1 local supplier",
        "class 2 local supplier",
        "class-i",
        "class-ii",
        "local content",
    ],

    "allowed_suppliers": [
        "allow participation only from class 1/class 2 local suppliers",
        "class 1/class 2 local suppliers",
        "only class-i and class-ii local suppliers",
        "eligible to bid",
        "local suppliers",
    ],

    "documents_required": [
        "document required from seller",
        "experience criteria",
        "bidder turnover",
        "certificate requested in atc",
        "additional doc",
        "compliance of boq specification",
    ],

    "eligibility": [
        "experience criteria",
        "past project experience",
        "bidder turnover",
        "financial criteria",
        "bis licence",
        "type test certificate",
        "approval certificates",
        "iso 9001",
        "net worth",
        "material test certificate",
        "performance certificate",
        "ipv6",
    ],
}


# ============================================================================
# LOAD JSON
# ============================================================================

def load_json(path: Path) -> Any:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


# ============================================================================
# CHUNK EXTRACTION
# ============================================================================

def find_chunk_objects(
    obj: Any,
) -> List[Dict[str, Any]]:

    found: List[Dict[str, Any]] = []

    def walk(value: Any) -> None:

        if isinstance(value, dict):

            looks_like_chunk = (
                "chunk_id" in value
                or "chunk" in value
                or "text" in value
                or "embedding_text" in value
            )

            if looks_like_chunk:
                found.append(value)

            for child in value.values():
                walk(child)

        elif isinstance(value, list):

            for child in value:
                walk(child)

    walk(obj)

    # Deduplicate
    unique: List[Dict[str, Any]] = []
    seen = set()

    for item in found:

        cid = (
            item.get("chunk_id")
            or item.get("id")
            or item.get("chunk")
        )

        if cid is None:
            cid = id(item)

        if cid in seen:
            continue

        seen.add(cid)
        unique.append(item)

    return unique


def load_chunks() -> List[Dict[str, Any]]:

    global _CHUNKS

    if _CHUNKS is not None:
        return _CHUNKS

    raw = load_json(CHUNKS_PATH)

    chunks = find_chunk_objects(raw)

    if not chunks:
        raise RuntimeError(
            f"No chunk objects found in {CHUNKS_PATH}"
        )

    _CHUNKS = chunks

    return _CHUNKS


# ============================================================================
# CHUNK HELPERS
# ============================================================================

def get_chunk_id(
    chunk: Dict[str, Any],
) -> str:

    for key in (
        "chunk_id",
        "id",
        "chunk",
    ):

        value = chunk.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    metadata = chunk.get("metadata")

    if isinstance(metadata, dict):

        for key in (
            "chunk_id",
            "id",
        ):

            value = metadata.get(key)

            if value:
                return str(value)

    return f"chunk_{id(chunk)}"


def get_chunk_text(
    chunk: Dict[str, Any],
) -> str:

    for key in (
        "text",
        "chunk_text",
        "content",
        "page_content",
        "embedding_text",
    ):

        value = chunk.get(key)

        if isinstance(value, str) and value.strip():
            return value

    return ""


def get_embedding_text(
    chunk: Dict[str, Any],
) -> str:

    for key in (
        "embedding_text",
        "text",
        "chunk_text",
        "content",
        "page_content",
    ):

        value = chunk.get(key)

        if isinstance(value, str) and value.strip():
            return value

    return ""


def get_metadata(
    chunk: Dict[str, Any],
) -> Dict[str, Any]:

    metadata = chunk.get("metadata")

    if isinstance(metadata, dict):
        return metadata

    return {}


# ============================================================================
# BID EXTRACTION
# ============================================================================

def get_bid_from_chunk(
    chunk: Dict[str, Any],
) -> Optional[str]:

    candidates = [
        chunk.get("bid_number"),
        chunk.get("bid"),
        chunk.get("bid_id"),
        chunk.get("tender_bid"),
    ]

    metadata = get_metadata(chunk)

    candidates.extend(
        [
            metadata.get("bid_number"),
            metadata.get("bid"),
            metadata.get("bid_id"),
        ]
    )

    text = get_chunk_text(chunk)

    for value in candidates:

        if not value:
            continue

        match = BID_PATTERN.search(str(value))

        if match:
            return match.group(0).upper()

    match = BID_PATTERN.search(text)

    if match:
        return match.group(0).upper()

    return None


def chunk_belongs_to_bid(
    chunk: Dict[str, Any],
    bid_number: Optional[str],
) -> bool:

    if not bid_number:
        return True

    chunk_bid = get_bid_from_chunk(chunk)

    # Important:
    # If the question specifies a bid, do NOT allow
    # unrelated chunks with another bid.
    if chunk_bid:
        return (
            chunk_bid.upper()
            == bid_number.upper()
        )

    # If chunk has no bid metadata, inspect text.
    text = get_chunk_text(chunk)

    if bid_number.upper() in text.upper():
        return True

    # Unknown bid association is rejected for a bid-specific query.
    return False


# ============================================================================
# FIELD EXTRACTION
# ============================================================================

def extract_field_objects(
    chunk: Dict[str, Any],
) -> List[Dict[str, Any]]:

    fields: List[Dict[str, Any]] = []

    possible_keys = [
        "fields",
        "metadata_fields",
        "structured_fields",
        "field_values",
        "extracted_fields",
    ]

    for key in possible_keys:

        value = chunk.get(key)

        if isinstance(value, list):

            for item in value:

                if isinstance(item, dict):

                    fields.append(item)

        elif isinstance(value, dict):

            for field_name, field_value in value.items():

                fields.append(
                    {
                        "field": field_name,
                        "value": field_value,
                    }
                )

    if chunk.get("field") is not None:

        fields.append(
            {
                "field": chunk.get("field"),
                "value": chunk.get("value"),
            }
        )

    metadata = get_metadata(chunk)

    if metadata.get("field") is not None:

        fields.append(
            {
                "field": metadata.get("field"),
                "value": metadata.get("value"),
            }
        )

    return fields


def extract_inline_fields(
    chunk: Dict[str, Any],
) -> List[Dict[str, Any]]:

    text = get_chunk_text(chunk)

    if not text:
        return []

    results: List[Dict[str, Any]] = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        if "|" not in line:
            continue

        left, right = line.split("|", 1)

        left = left.strip()
        right = right.strip()

        if not left or not right:
            continue

        if len(left) > 180:
            continue

        results.append(
            {
                "field": left,
                "value": right,
            }
        )

    return results


def get_all_fields(
    chunk: Dict[str, Any],
) -> List[Dict[str, Any]]:

    fields: List[Dict[str, Any]] = []

    fields.extend(
        extract_field_objects(chunk)
    )

    fields.extend(
        extract_inline_fields(chunk)
    )

    result: List[Dict[str, Any]] = []

    seen = set()

    for item in fields:

        field = str(
            item.get("field", "")
        ).strip()

        value = str(
            item.get("value", "")
        ).strip()

        if not field and not value:
            continue

        key = (
            compact_text(field),
            compact_text(value),
        )

        if key in seen:
            continue

        seen.add(key)

        result.append(
            {
                "field": field or None,
                "value": value or None,
            }
        )

    return result


# ============================================================================
# FIELD MATCHING
# ============================================================================

def field_matches_query(
    field: str,
    query_type: Optional[str],
) -> bool:

    if not field or not query_type:
        return False

    field_norm = compact_text(field)

    patterns = FIELD_PATTERNS.get(
        query_type,
        [],
    )

    for pattern in patterns:

        pattern_norm = compact_text(pattern)

        if field_norm == pattern_norm:
            return True

        if pattern_norm in field_norm:
            return True

    return False


# ============================================================================
# STRUCTURED SEARCH
# ============================================================================

def structured_search(
    chunks: List[Dict[str, Any]],
    query_type: Optional[str],
    bid_number: Optional[str],
) -> List[Dict[str, Any]]:

    if not query_type:
        return []

    results: List[Dict[str, Any]] = []

    for chunk in chunks:

        if not chunk_belongs_to_bid(
            chunk,
            bid_number,
        ):
            continue

        fields = get_all_fields(chunk)

        for field_item in fields:

            field = field_item.get("field")
            value = field_item.get("value")

            if not field:
                continue

            if not field_matches_query(
                field,
                query_type,
            ):
                continue

            # Exact field match
            score = 100.0

            results.append(
                {
                    "chunk": chunk,
                    "field": field,
                    "value": value,
                    "structured_score": score,
                    "match_type": "structured",
                }
            )

    return results


# ============================================================================
# SPECIAL EVIDENCE EXTRACTION
# ============================================================================

def query_evidence_score(
    text: str,
    query_type: Optional[str],
) -> Tuple[float, List[str]]:

    if not query_type:
        return 0.0, []

    text_norm = normalize_text(text)

    score = 0.0
    matches: List[str] = []

    for term in QUERY_TERMS.get(
        query_type,
        [],
    ):

        term_norm = normalize_text(term)

        if not term_norm:
            continue

        if term_norm in text_norm:

            matches.append(term)

            word_count = len(
                term_norm.split()
            )

            if word_count >= 5:
                score += 4.0
            elif word_count >= 3:
                score += 2.5
            else:
                score += 1.0

    for phrase in QUERY_PHRASES.get(
        query_type,
        [],
    ):

        phrase_norm = normalize_text(
            phrase
        )

        if (
            phrase_norm
            and phrase_norm in text_norm
        ):

            score += 5.0

            if phrase not in matches:
                matches.append(phrase)

    return min(score, 30.0), matches


# ============================================================================
# LEXICAL SCORE
# ============================================================================

STOPWORDS = {
    "what",
    "are",
    "the",
    "is",
    "for",
    "of",
    "in",
    "on",
    "to",
    "from",
    "how",
    "much",
    "many",
    "which",
    "who",
    "can",
    "be",
    "and",
    "a",
    "an",
    "this",
    "that",
    "do",
    "does",
    "their",
    "please",
    "tell",
    "me",
}


def lexical_score(
    question: str,
    text: str,
) -> float:

    q_tokens = set(
        tokenize(question)
    ) - STOPWORDS

    t_tokens = set(
        tokenize(text)
    )

    if not q_tokens or not t_tokens:
        return 0.0

    overlap = q_tokens.intersection(
        t_tokens
    )

    return len(overlap) / max(
        len(q_tokens),
        1,
    )


# ============================================================================
# SPECIAL QUERY SCORING
# ============================================================================

def query_specific_score(
    question: str,
    text: str,
    field: Optional[str],
    value: Optional[str],
    query_type: Optional[str],
) -> Tuple[float, List[str]]:

    if not query_type:
        return 0.0, []

    text_norm = normalize_text(text)
    field_norm = normalize_text(field or "")
    value_norm = normalize_text(value or "")

    score = 0.0
    matches: List[str] = []

    # ------------------------------------------------------------
    # Exact field
    # ------------------------------------------------------------

    if field and field_matches_query(
        field,
        query_type,
    ):

        score += 50.0
        matches.append("exact field")

    # ------------------------------------------------------------
    # EXACT FIELD QUERY TYPES
    # ------------------------------------------------------------

    if query_type == "emd":

        if "emd amount" in field_norm:
            score += 100.0

        if value_norm:
            score += 10.0

    elif query_type == "bid_validity":

        if "bid offer validity" in field_norm:
            score += 100.0

    elif query_type == "bid_opening":

        if "bid opening date/time" in field_norm:
            score += 100.0

        elif "bid opening date" in field_norm:
            score += 80.0

    elif query_type == "bid_end":

        if "bid end date/time" in field_norm:
            score += 100.0

        elif "bid end date" in field_norm:
            score += 80.0

    elif query_type == "total_quantity":

        if "total quantity" in field_norm:
            score += 100.0

    elif query_type == "bid_type":

        if "type of bid" in field_norm:
            score += 100.0

        if "two packet bid" in value_norm:
            score += 30.0

    elif query_type == "auto_extension_count":

        if (
            "number of auto extension count"
            in field_norm
        ):
            score += 120.0

        elif "auto extension count" in field_norm:
            score += 80.0

    elif query_type == "technical_clarification":

        if (
            "time allowed for technical clarifications"
            in field_norm
        ):
            score += 120.0

        elif (
            "technical clarifications"
            in field_norm
        ):
            score += 80.0

    # ------------------------------------------------------------
    # EMD EXEMPTION
    # ------------------------------------------------------------

    elif query_type == "emd_exemption":

        if "emd exemption" in text_norm:
            score += 40.0

        if "bidder seeking emd exemption" in text_norm:
            score += 60.0

        if (
            "supporting document"
            in text_norm
        ):
            score += 20.0

        if (
            "relevant category"
            in text_norm
        ):
            score += 15.0

        if (
            "manufacturers for goods"
            in text_norm
        ):
            score += 25.0

        if (
            "service providers for services"
            in text_norm
        ):
            score += 25.0

        if "traders are excluded" in text_norm:
            score += 25.0

    # ------------------------------------------------------------
    # PURCHASE PREFERENCE
    # ------------------------------------------------------------

    elif query_type == "purchase_preference":

        if (
            "purchase preference to mii sellers"
            in text_norm
        ):
            score += 100.0

        if (
            "maximum percentage of bid quantity"
            in text_norm
        ):
            score += 80.0

        if "purchase preference" in text_norm:
            score += 30.0

        if "mii sellers" in text_norm:
            score += 30.0

        if "make in india" in text_norm:
            score += 25.0

        if "class 1" in text_norm:
            score += 20.0

        if "class 2" in text_norm:
            score += 20.0

        if "local content" in text_norm:
            score += 20.0

    # ------------------------------------------------------------
    # ALLOWED SUPPLIERS
    # ------------------------------------------------------------

    elif query_type == "allowed_suppliers":

        if (
            "allow participation only"
            in text_norm
        ):
            score += 100.0

        if (
            "class 1/class 2 local suppliers"
            in text_norm
        ):
            score += 100.0

        if (
            "only class-i and class-ii"
            in text_norm
        ):
            score += 100.0

        if "eligible to bid" in text_norm:
            score += 40.0

        if "local supplier" in text_norm:
            score += 30.0

        if "class 1" in text_norm:
            score += 15.0

        if "class 2" in text_norm:
            score += 15.0

    # ------------------------------------------------------------
    # DOCUMENTS REQUIRED
    # ------------------------------------------------------------

    elif query_type == "documents_required":

        if (
            "document required from seller"
            in text_norm
        ):
            score += 100.0

        if "experience criteria" in text_norm:
            score += 25.0

        if "bidder turnover" in text_norm:
            score += 25.0

        if "certificate requested in atc" in text_norm:
            score += 20.0

        if "additional doc 1" in text_norm:
            score += 15.0

        if "additional doc 2" in text_norm:
            score += 15.0

        if "compliance of boq" in text_norm:
            score += 20.0

    # ------------------------------------------------------------
    # ELIGIBILITY
    # ------------------------------------------------------------

    elif query_type == "eligibility":

        eligibility_terms = [
            "experience criteria",
            "past project experience",
            "bidder turnover",
            "turnover",
            "financial criteria",
            "bis licence",
            "type test certificate",
            "approval certificates",
            "iso 9001",
            "net worth",
            "ipv6",
            "material test certificate",
            "performance certificate",
        ]

        for term in eligibility_terms:

            if term in text_norm:

                score += 15.0
                matches.append(term)

    return score, matches


# ============================================================================
# SPECIAL KEYWORD FALLBACK
# ============================================================================

def keyword_fallback_search(
    question: str,
    chunks: List[Dict[str, Any]],
    query_type: str,
    bid_number: Optional[str],
) -> List[Dict[str, Any]]:

    results: List[Dict[str, Any]] = []

    for chunk in chunks:

        if not chunk_belongs_to_bid(
            chunk,
            bid_number,
        ):
            continue

        text = get_chunk_text(chunk)

        if not text:
            continue

        evidence, evidence_matches = (
            query_evidence_score(
                text,
                query_type,
            )
        )

        lexical = lexical_score(
            question,
            text,
        )

        query_score, query_matches = (
            query_specific_score(
                question,
                text,
                None,
                None,
                query_type,
            )
        )

        total = (
            evidence
            + lexical * 20.0
            + query_score
        )

        if total <= 0:
            continue

        results.append(
            {
                "chunk": chunk,
                "field": None,
                "value": None,
                "semantic_score": 0.0,
                "lexical_score": round(
                    lexical,
                    4,
                ),
                "structured_score": 0.0,
                "evidence_score": round(
                    evidence,
                    4,
                ),
                "query_specific_score": round(
                    query_score,
                    4,
                ),
                "evidence_matches": (
                    evidence_matches
                ),
                "query_matches": (
                    query_matches
                ),
                "final_score": round(
                    total,
                    4,
                ),
                "match_type": "keyword",
            }
        )

    results.sort(
        key=lambda x: x["final_score"],
        reverse=True,
    )

    return results


# ============================================================================
# EMBEDDING MODEL
# ============================================================================

def load_embedding_model():

    global _MODEL

    if _MODEL is not None:
        return _MODEL

    print("Loading embedding model...")

    try:

        from sentence_transformers import (
            SentenceTransformer,
        )

        _MODEL = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

    except Exception as exc:

        raise RuntimeError(
            "Could not load embedding model.\n"
            f"Model: {EMBEDDING_MODEL_NAME}\n"
            f"Error: {exc}"
        )

    return _MODEL


# ============================================================================
# EMBEDDINGS
# ============================================================================

def load_embeddings() -> np.ndarray:

    global _EMBEDDINGS

    if _EMBEDDINGS is not None:
        return _EMBEDDINGS

    if not EMBEDDINGS_PATH.exists():

        raise FileNotFoundError(
            f"Embeddings file not found: "
            f"{EMBEDDINGS_PATH}"
        )

    embeddings = np.load(
        EMBEDDINGS_PATH,
        allow_pickle=False,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(
            1,
            -1,
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True,
    )

    norms[norms == 0] = 1.0

    embeddings = embeddings / norms

    _EMBEDDINGS = embeddings

    return _EMBEDDINGS


# ============================================================================
# MAPPING
# ============================================================================

def load_mapping() -> Any:

    global _MAPPING

    if _MAPPING is not None:
        return _MAPPING

    if not MAPPING_PATH.exists():

        _MAPPING = None

        return None

    try:

        _MAPPING = load_json(
            MAPPING_PATH
        )

    except Exception:

        _MAPPING = None

    return _MAPPING


def mapping_chunk_ids(
    mapping: Any,
) -> List[str]:

    if mapping is None:
        return []

    ids: List[str] = []

    if isinstance(mapping, list):

        for item in mapping:

            if isinstance(item, str):

                ids.append(item)

            elif isinstance(item, dict):

                cid = (
                    item.get("chunk_id")
                    or item.get("id")
                    or item.get("chunk")
                )

                if cid:
                    ids.append(str(cid))

    elif isinstance(mapping, dict):

        # Preserve numeric ordering when keys are
        # embedding indexes.
        items = list(mapping.items())

        try:
            items.sort(
                key=lambda pair: int(pair[0])
            )
        except Exception:
            pass

        for _, value in items:

            if isinstance(value, str):

                ids.append(value)

            elif isinstance(value, dict):

                cid = (
                    value.get("chunk_id")
                    or value.get("id")
                    or value.get("chunk")
                )

                if cid:
                    ids.append(str(cid))

    return ids


# ============================================================================
# SEMANTIC SEARCH
# ============================================================================

def semantic_search(
    question: str,
    chunks: List[Dict[str, Any]],
    bid_number: Optional[str],
) -> List[Dict[str, Any]]:

    embeddings = load_embeddings()
    model = load_embedding_model()

    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32,
    )

    if query_embedding.ndim > 1:
        query_embedding = query_embedding[0]

    mapping = load_mapping()

    mapped_ids = mapping_chunk_ids(
        mapping
    )

    chunk_by_id = {
        get_chunk_id(chunk): chunk
        for chunk in chunks
    }

    candidates: List[Dict[str, Any]] = []

    # ------------------------------------------------------------
    # Mapping available
    # ------------------------------------------------------------

    if (
        mapped_ids
        and len(mapped_ids)
        == len(embeddings)
    ):

        scores = np.dot(
            embeddings,
            query_embedding,
        )

        for index, score in enumerate(
            scores
        ):

            chunk_id = mapped_ids[index]

            chunk = chunk_by_id.get(
                chunk_id
            )

            if chunk is None:
                continue

            if not chunk_belongs_to_bid(
                chunk,
                bid_number,
            ):
                continue

            candidates.append(
                {
                    "chunk": chunk,
                    "semantic_score": float(
                        score
                    ),
                }
            )

    # ------------------------------------------------------------
    # Fallback: row order
    # ------------------------------------------------------------

    else:

        limit = min(
            len(embeddings),
            len(chunks),
        )

        scores = np.dot(
            embeddings[:limit],
            query_embedding,
        )

        for index, score in enumerate(
            scores
        ):

            chunk = chunks[index]

            if not chunk_belongs_to_bid(
                chunk,
                bid_number,
            ):
                continue

            candidates.append(
                {
                    "chunk": chunk,
                    "semantic_score": float(
                        score
                    ),
                }
            )

    candidates.sort(
        key=lambda x: x[
            "semantic_score"
        ],
        reverse=True,
    )

    return candidates[:SEMANTIC_TOP_K]


# ============================================================================
# RESULT CREATION
# ============================================================================

def make_result(
    question: str,
    chunk: Dict[str, Any],
    query_type: Optional[str],
    semantic: float = 0.0,
    structured: float = 0.0,
    field: Optional[str] = None,
    value: Optional[str] = None,
) -> Dict[str, Any]:

    text = get_chunk_text(chunk)

    lexical = lexical_score(
        question,
        text,
    )

    evidence, evidence_matches = (
        query_evidence_score(
            text,
            query_type,
        )
    )

    query_specific, query_matches = (
        query_specific_score(
            question,
            text,
            field,
            value,
            query_type,
        )
    )

    # Structured field is intentionally dominant.
    final_score = (
        structured
        + semantic * 10.0
        + lexical * 20.0
        + evidence
        + query_specific
    )

    return {
        "chunk": chunk,
        "field": field,
        "value": value,

        "semantic_score": round(
            float(semantic),
            4,
        ),

        "lexical_score": round(
            float(lexical),
            4,
        ),

        "structured_score": round(
            float(structured),
            4,
        ),

        "evidence_score": round(
            float(evidence),
            4,
        ),

        "query_specific_score": round(
            float(query_specific),
            4,
        ),

        "evidence_matches": (
            evidence_matches
        ),

        "query_matches": (
            query_matches
        ),

        "final_score": round(
            float(final_score),
            4,
        ),

        "match_type": (
            "structured"
            if structured > 0
            else "hybrid"
        ),
    }


# ============================================================================
# DEDUPLICATION
# ============================================================================

def deduplicate_results(
    results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    # First keep the BEST result for every chunk.
    best_by_chunk: Dict[
        str,
        Dict[str, Any]
    ] = {}

    for result in results:

        chunk = result.get(
            "chunk",
            {},
        )

        chunk_id = get_chunk_id(
            chunk
        )

        current = best_by_chunk.get(
            chunk_id
        )

        if (
            current is None
            or result.get(
                "final_score",
                0.0,
            )
            > current.get(
                "final_score",
                0.0,
            )
        ):

            best_by_chunk[
                chunk_id
            ] = result

    unique = list(
        best_by_chunk.values()
    )

    unique.sort(
        key=lambda x: x.get(
            "final_score",
            0.0,
        ),
        reverse=True,
    )

    return unique


# ============================================================================
# SPECIAL FINAL FILTERS
# ============================================================================

def final_filter(
    results: List[Dict[str, Any]],
    query_type: Optional[str],
) -> List[Dict[str, Any]]:

    if not results:
        return []

    # ------------------------------------------------------------
    # Exact field questions
    # ------------------------------------------------------------

    if query_type in EXACT_QUERY_TYPES:

        structured = [
            result
            for result in results
            if result.get(
                "structured_score",
                0.0,
            ) > 0
        ]

        if structured:
            return structured[:1]

        return results[:3]

    # ------------------------------------------------------------
    # EMD EXEMPTION
    # ------------------------------------------------------------

    if query_type == "emd_exemption":

        relevant = []

        for result in results:

            text = normalize_text(
                get_chunk_text(
                    result["chunk"]
                )
            )

            hits = 0

            for phrase in (
                "emd exemption",
                "bidder seeking emd exemption",
                "supporting document",
                "manufacturers for goods",
                "service providers for services",
                "traders are excluded",
            ):

                if phrase in text:
                    hits += 1

            if hits >= 1:
                result["_relevance_hits"] = hits
                relevant.append(result)

        relevant.sort(
            key=lambda x: (
                x.get(
                    "_relevance_hits",
                    0,
                ),
                x.get(
                    "final_score",
                    0.0,
                ),
            ),
            reverse=True,
        )

        return relevant[:3]

    # ------------------------------------------------------------
    # PURCHASE PREFERENCE
    # ------------------------------------------------------------

    if query_type == "purchase_preference":

        relevant = []

        for result in results:

            text = normalize_text(
                get_chunk_text(
                    result["chunk"]
                )
            )

            hits = 0

            important_phrases = [
                "purchase preference to mii sellers",
                "maximum percentage of bid quantity",
                "purchase preference",
                "mii sellers",
                "make in india",
                "local content",
                "class 1 local supplier",
                "class 2 local supplier",
                "class-i",
                "class-ii",
            ]

            for phrase in important_phrases:

                if phrase in text:
                    hits += 1

            if hits > 0:

                result["_relevance_hits"] = hits

                relevant.append(result)

        relevant.sort(
            key=lambda x: (
                x.get(
                    "_relevance_hits",
                    0,
                ),
                x.get(
                    "final_score",
                    0.0,
                ),
            ),
            reverse=True,
        )

        return relevant[:5]

    # ------------------------------------------------------------
    # ALLOWED SUPPLIERS
    # ------------------------------------------------------------

    if query_type == "allowed_suppliers":

        relevant = []

        for result in results:

            text = normalize_text(
                get_chunk_text(
                    result["chunk"]
                )
            )

            hits = 0

            important_phrases = [
                "allow participation only",
                "class 1/class 2 local suppliers",
                "only class-i and class-ii",
                "eligible to bid",
                "local supplier",
            ]

            for phrase in important_phrases:

                if phrase in text:
                    hits += 1

            if hits > 0:

                result["_relevance_hits"] = hits

                relevant.append(result)

        relevant.sort(
            key=lambda x: (
                x.get(
                    "_relevance_hits",
                    0,
                ),
                x.get(
                    "final_score",
                    0.0,
                ),
            ),
            reverse=True,
        )

        return relevant[:3]

    # ------------------------------------------------------------
    # DOCUMENTS REQUIRED
    # ------------------------------------------------------------

    if query_type == "documents_required":

        relevant = []

        for result in results:

            text = normalize_text(
                get_chunk_text(
                    result["chunk"]
                )
            )

            hits = 0

            for phrase in [
                "document required from seller",
                "experience criteria",
                "bidder turnover",
                "certificate requested in atc",
                "additional doc",
                "compliance of boq specification",
            ]:

                if phrase in text:
                    hits += 1

            if hits > 0:

                result["_relevance_hits"] = hits

                relevant.append(result)

        relevant.sort(
            key=lambda x: (
                x.get(
                    "_relevance_hits",
                    0,
                ),
                x.get(
                    "final_score",
                    0.0,
                ),
            ),
            reverse=True,
        )

        return relevant[:5]

    # ------------------------------------------------------------
    # ELIGIBILITY
    # ------------------------------------------------------------

    if query_type == "eligibility":

        relevant = []

        terms = [
            "experience criteria",
            "past project experience",
            "bidder turnover",
            "turnover",
            "financial criteria",
            "bis licence",
            "type test certificate",
            "approval certificates",
            "iso 9001",
            "net worth",
            "ipv6",
            "material test certificate",
            "performance certificate",
        ]

        for result in results:

            text = normalize_text(
                get_chunk_text(
                    result["chunk"]
                )
            )

            hits = sum(
                1
                for term in terms
                if term in text
            )

            if hits > 0:

                result["_relevance_hits"] = hits

                relevant.append(result)

        relevant.sort(
            key=lambda x: (
                x.get(
                    "_relevance_hits",
                    0,
                ),
                x.get(
                    "final_score",
                    0.0,
                ),
            ),
            reverse=True,
        )

        return relevant[:8]

    return results[:FINAL_TOP_K]


# ============================================================================
# MAIN RETRIEVAL
# ============================================================================

def retrieve(
    question: str,
    top_k: int = FINAL_TOP_K,
) -> Dict[str, Any]:

    if not question or not question.strip():

        return {
            "question": question,
            "query_type": None,
            "bid_number": None,
            "result_count": 0,
            "results": [],
        }

    question = question.strip()

    # ------------------------------------------------------------
    # Detect query
    # ------------------------------------------------------------

    query_type = detect_query_type(
        question
    )

    # ------------------------------------------------------------
    # Detect bid
    # ------------------------------------------------------------

    bid_number = extract_bid_number(
        question
    )

    # ------------------------------------------------------------
    # Load chunks
    # ------------------------------------------------------------

    chunks = load_chunks()

    # ------------------------------------------------------------
    # Exact structured retrieval
    # ------------------------------------------------------------

    structured_results = (
        structured_search(
            chunks,
            query_type,
            bid_number,
        )
    )

    combined: List[
        Dict[str, Any]
    ] = []

    # ------------------------------------------------------------
    # Add structured results
    # ------------------------------------------------------------

    for item in structured_results:

        result = make_result(
            question=question,
            chunk=item["chunk"],
            query_type=query_type,
            semantic=0.0,
            structured=item[
                "structured_score"
            ],
            field=item.get("field"),
            value=item.get("value"),
        )

        combined.append(result)

    # ------------------------------------------------------------
    # Keyword search
    #
    # IMPORTANT:
    # This is performed BEFORE semantic search for broad queries.
    # This allows explicit tender fields to beat generic semantic
    # similarity.
    # ------------------------------------------------------------

    if query_type:

        keyword_results = (
            keyword_fallback_search(
                question=question,
                chunks=chunks,
                query_type=query_type,
                bid_number=bid_number,
            )
        )

        combined.extend(
            keyword_results[:SEMANTIC_TOP_K]
        )

    # ------------------------------------------------------------
    # Semantic search
    #
    # Only needed for:
    #   - unknown query
    #   - broad queries
    #   - cases where structured/keyword evidence is weak
    # ------------------------------------------------------------

    should_use_semantic = (
        query_type is None
        or query_type in BROAD_QUERY_TYPES
        or not structured_results
    )

    if should_use_semantic:

        try:

            semantic_results = (
                semantic_search(
                    question,
                    chunks,
                    bid_number,
                )
            )

            for item in semantic_results:

                chunk = item["chunk"]

                semantic_score = safe_float(
                    item.get(
                        "semantic_score"
                    )
                )

                matched_field = None
                matched_value = None

                # Attach the best matching field.
                for field_item in (
                    get_all_fields(chunk)
                ):

                    field = field_item.get(
                        "field"
                    )

                    if field_matches_query(
                        field or "",
                        query_type,
                    ):

                        matched_field = field
                        matched_value = (
                            field_item.get(
                                "value"
                            )
                        )

                        break

                result = make_result(
                    question=question,
                    chunk=chunk,
                    query_type=query_type,
                    semantic=max(
                        semantic_score,
                        0.0,
                    ),
                    structured=(
                        50.0
                        if matched_field
                        else 0.0
                    ),
                    field=matched_field,
                    value=matched_value,
                )

                combined.append(result)

        except Exception as exc:

            print(
                "Warning: semantic search "
                f"unavailable: {exc}"
            )

    # ------------------------------------------------------------
    # Deduplicate
    # ------------------------------------------------------------

    combined = deduplicate_results(
        combined
    )

    # ------------------------------------------------------------
    # Sort
    # ------------------------------------------------------------

    combined.sort(
        key=lambda x: x.get(
            "final_score",
            0.0,
        ),
        reverse=True,
    )

    # ------------------------------------------------------------
    # Final query-specific filtering
    # ------------------------------------------------------------

    filtered = final_filter(
        combined,
        query_type,
    )

    # ------------------------------------------------------------
    # Final top-k
    # ------------------------------------------------------------

    filtered = filtered[:top_k]

    # Remove internal temporary fields
    for result in filtered:
        result.pop(
            "_relevance_hits",
            None,
        )

    return {
        "question": question,
        "query_type": query_type,
        "bid_number": bid_number,
        "result_count": len(filtered),
        "results": filtered,
    }


# ============================================================================
# CONTEXT BUILDER
# ============================================================================

def build_context(
    retrieval_result: Dict[str, Any],
    max_chars: int = 18000,
) -> str:

    results = retrieval_result.get(
        "results",
        [],
    )

    parts: List[str] = []

    total_chars = 0

    for index, result in enumerate(
        results,
        start=1,
    ):

        chunk = result.get(
            "chunk",
            {},
        )

        chunk_id = get_chunk_id(
            chunk
        )

        field = result.get(
            "field"
        )

        value = result.get(
            "value"
        )

        text = get_chunk_text(
            chunk
        )

        block: List[str] = []

        block.append(
            f"[Evidence {index}]"
        )

        block.append(
            f"Chunk ID: {chunk_id}"
        )

        if field:

            block.append(
                f"Structured Field: {field}"
            )

        if value:

            block.append(
                f"Structured Value: {value}"
            )

        if text:

            block.append(
                "Tender Text:"
            )

            block.append(text)

        evidence_text = "\n".join(
            block
        )

        if (
            total_chars
            + len(evidence_text)
            > max_chars
        ):
            break

        parts.append(
            evidence_text
        )

        total_chars += len(
            evidence_text
        )

    return "\n\n".join(parts)


# ============================================================================
# DEBUG PRINT
# ============================================================================

def print_retrieval(
    result: Dict[str, Any],
) -> None:

    print()
    print("=" * 80)
    print("TENDER HYBRID RETRIEVER")
    print("=" * 80)

    print(
        f"Question: "
        f"{result.get('question')}"
    )

    print(
        f"Query type: "
        f"{result.get('query_type')}"
    )

    print(
        f"Bid number: "
        f"{result.get('bid_number')}"
    )

    print(
        f"Results: "
        f"{result.get('result_count', 0)}"
    )

    print()

    for index, item in enumerate(
        result.get("results", []),
        start=1,
    ):

        chunk = item.get(
            "chunk",
            {},
        )

        print("-" * 80)

        print(
            f"Rank: {index}"
        )

        print(
            f"Final Score: "
            f"{item.get('final_score', 0)}"
        )

        print(
            f"Semantic Score: "
            f"{item.get('semantic_score', 0)}"
        )

        print(
            f"Lexical Score: "
            f"{item.get('lexical_score', 0)}"
        )

        print(
            f"Structured Score: "
            f"{item.get('structured_score', 0)}"
        )

        print(
            f"Evidence Score: "
            f"{item.get('evidence_score', 0)}"
        )

        print(
            f"Query-Specific Score: "
            f"{item.get('query_specific_score', 0)}"
        )

        print(
            f"Field: "
            f"{item.get('field')}"
        )

        print(
            f"Value: "
            f"{item.get('value')}"
        )

        print(
            f"Chunk: "
            f"{get_chunk_id(chunk)}"
        )

        print(
            f"Evidence Matches: "
            f"{item.get('evidence_matches')}"
        )

        print(
            f"Query Matches: "
            f"{item.get('query_matches')}"
        )

        print("Text:")

        print(
            get_chunk_text(chunk)[:2500]
        )


# ============================================================================
# CLI TEST
# ============================================================================

if __name__ == "__main__":

    print("=" * 80)
    print("TENDER HYBRID RETRIEVER")
    print("=" * 80)

    question = input(
        "\nEnter your question: "
    ).strip()

    if not question:

        print("Exiting...")

    else:

        result = retrieve(
            question
        )

        print_retrieval(
            result
        )