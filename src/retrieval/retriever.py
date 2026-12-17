"""
Tender Document QA - Hybrid Retriever

Pipeline:

Question
   |
   +--> Detect Bid Number
   |
   +--> Detect Query Type
   |
   +--> Filter chunks by Bid Number
   |
   +--> Exact Structured Search
   |
   +--> Eligibility Structured Search
   |
   +--> Semantic Search using BGE + FAISS
   |
   +--> Return relevant results

Important:
- Exact structured questions NEVER depend on semantic similarity.
- Eligibility searches multiple categories.
- Every result keeps field/value/text so rag.py can answer deterministically.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from dotenv import load_dotenv

from backend_1.app.logging_config import logger
from src.vector_store.chroma_store import get_chroma_collection


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "chunks"
    / "chunks.json"
)

MAPPING_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "embeddings"
    / "chunk_mapping.json"
)



# ============================================================
# CONFIG
# ============================================================

# Must match the model used to create data/processed/embeddings/embeddings.npy.
# Jina v2 base English returns 768-dimensional vectors.
MODEL_NAME = "jina-embeddings-v2-base-en"
JINA_EMBEDDINGS_URL = "https://api.jina.ai/v1/embeddings"
EXPECTED_DIMENSION = 768

TOP_K = 8
ELIGIBILITY_TOP_K = 12
SEMANTIC_SEARCH_K = 50
REQUEST_TIMEOUT_SECONDS = 60

# Load the project-root .env without overriding environment variables already set.
load_dotenv(ROOT_DIR / ".env")


# ============================================================
# CACHE
# ============================================================

_CHUNKS = None
_CHUNKS_MTIME = None
_MAPPING = None
_MODEL = None


# ============================================================
# CONSTANTS
# ============================================================

NOT_AVAILABLE = (
    "The information is not available in the retrieved tender documents."
)


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_text(value: Any) -> str:

    if value is None:
        return ""

    text = str(value)

    text = text.replace("\xa0", " ")
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")

    text = re.sub(r"\s+", " ", text)

    return text.strip().lower()


def compact_text(value: Any) -> str:

    text = normalize_text(value)

    text = re.sub(
        r"[^a-z0-9%./:+()\- ]+",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


# ============================================================
# BID NUMBER
# ============================================================

BID_PATTERN = re.compile(
    r"\bGEM/\d{4}/B/\d+\b",
    re.IGNORECASE,
)


def detect_bid_number(
    query: str,
) -> Optional[str]:

    if not query:
        return None

    match = BID_PATTERN.search(query)

    if not match:
        return None

    return match.group(0).upper()


# Backward compatibility
extract_bid_number = detect_bid_number


# ============================================================
# QUERY TYPE
# ============================================================

def detect_query_type(
    query: str,
) -> Optional[str]:

    q = normalize_text(query)

    if not q:
        return None

    # --------------------------------------------------------
    # IMPORTANT DATES (start date, bid end date, bid opening date)
    # Must be checked before individual date detectors.
    # --------------------------------------------------------

    if (
        "important dates" in q
        or "important date" in q
        or "all tender dates" in q
        or "all bid dates" in q
        or "key dates" in q and ("tender" in q or "bid" in q)
    ):
        return "important_dates"

    # --------------------------------------------------------
    # PRE-BID MEETING / CONFERENCE
    # Checked before the date detectors so that questions such as
    # "pre-bid meeting date" are not mistaken for other date types.
    # --------------------------------------------------------

    if re.search(r"\bpre[\s\-]*bid", q):
        return "pre_bid"

    # --------------------------------------------------------
    # TENDER ISSUE / DOCUMENT DATE (the PDF header uses "Dated:")
    # --------------------------------------------------------

    if (
        "start date" in q
        or "tender date" in q
        or "date of tender" in q
        or "document date" in q
        or "dated" in q and ("date" in q or "start" in q)
    ):
        return "start_date"

    # --------------------------------------------------------
    # GRIEVANCE REDRESSAL CONTACT
    # --------------------------------------------------------

    if (
        "grievance" in q
        or "redressal" in q
        or ("contact" in q and ("hod" in q or "buyer" in q))
    ):
        return "grievance_contact"

    # --------------------------------------------------------
    # BID TO RA
    # --------------------------------------------------------

    if (
        "bid to ra" in q
        or "reverse auction" in q
        or "reverse-auction" in q
        or "ra enabled" in q
    ):
        return "bid_to_ra"

    # --------------------------------------------------------
    # EMD EXEMPTION
    # --------------------------------------------------------

    if (
        ("emd" in q or "earnest money" in q)
        and (
            "exemption" in q
            or "exempt" in q
            or "waiver" in q
        )
    ):
        return "emd_exemption"

    # --------------------------------------------------------
    # EMD AMOUNT
    # --------------------------------------------------------

    if (
        ("emd" in q or "earnest money" in q)
        and (
            "amount" in q
            or "how much" in q
            or "value" in q
        )
    ):
        return "emd"

    # --------------------------------------------------------
    # BID OPENING
    # --------------------------------------------------------

    opening_phrases = [
        "bid opening",
        "opening date",
        "opening time",
        "opening datetime",
        "opening date time",
        "bid opens",
        "bid open",
        "when does the bid open",
        "when will the bid open",
        "when does the tender open",
        "when will the tender open",
        "when will the bid be opened",
        "when will the tender be opened",
        "when is the bid opened",
        "when is the tender opened",
        "what is the bid opening",
    ]

    if any(
        phrase in q
        for phrase in opening_phrases
    ):
        return "bid_opening"

    if re.search(
        r"\bwhen\s+does\b.*\bopen(?:ed)?\b",
        q,
    ):
        return "bid_opening"

    if re.search(
        r"\bwhen\s+will\b.*\bopen(?:ed)?\b",
        q,
    ):
        return "bid_opening"

    if re.search(
        r"\bwhen\s+is\b.*\bopen(?:ed)?\b",
        q,
    ):
        return "bid_opening"

    # --------------------------------------------------------
    # BID END
    # --------------------------------------------------------

    end_phrases = [
        "bid end",
        "bid end date",
        "bid end time",
        "end date",
        "end time",
        "ending date",
        "ending time",
        "closing date",
        "closing time",
        "closing datetime",
        "bid closing",
        "bid closing date",
        "bid closing time",
        "bid close",
        "bid closes",
        "tender closing",
        "tender closing date",
        "tender closing time",
        "tender close",
        "tender closes",
        "submission deadline",
        "bid submission deadline",
        "tender submission deadline",
        "last date for submission",
        "last date of submission",
        "last date to submit",
        "last date for bid submission",
        "bid deadline",
        "tender deadline",
    ]

    if any(
        phrase in q
        for phrase in end_phrases
    ):
        return "bid_end"

    if re.search(
        r"\bwhen\s+does\b.*\bclose\b",
        q,
    ):
        return "bid_end"

    if re.search(
        r"\bwhen\s+will\b.*\bclose\b",
        q,
    ):
        return "bid_end"

    if re.search(
        r"\bwhen\s+does\b.*\bend\b",
        q,
    ):
        return "bid_end"

    if re.search(
        r"\bwhen\s+will\b.*\bend\b",
        q,
    ):
        return "bid_end"

    # --------------------------------------------------------
    # BID VALIDITY
    # --------------------------------------------------------

    if (
        "bid validity" in q
        or "offer validity" in q
        or "bid offer validity" in q
        or "offer valid" in q
        or "how long is the offer valid" in q
        or "validity of bid" in q
        or "validity of the bid" in q
        or "how many days is the bid valid" in q
        or "how many days is the offer valid" in q
        or "for how long is the offer valid" in q
        or "for how long is the bid valid" in q
        or "valid for how many days" in q
    ):
        return "bid_validity"

    # --------------------------------------------------------
    # TOTAL QUANTITY
    # --------------------------------------------------------

    if (
        "total quantity" in q
        or "quantity required" in q
        or "required quantity" in q
        or "how many items" in q
        or "how many units" in q
        or "units required" in q
        or "number of units" in q
        or "number of items" in q
        or "total number of items" in q
        or (
            "how many" in q
            and (
                "unit" in q
                or "item" in q
                or "quantity" in q
            )
        )
    ):
        return "total_quantity"

    # --------------------------------------------------------
    # BID TYPE
    # --------------------------------------------------------

    if (
        "type of bid" in q
        or "bid type" in q
    ):
        return "bid_type"

    # --------------------------------------------------------
    # AUTO EXTENSION COUNT
    # --------------------------------------------------------

    if (
        "auto extension count" in q
        or "number of auto extension" in q
        or "number of extensions" in q
        or "auto-extension count" in q
    ):
        return "auto_extension_count"

    # --------------------------------------------------------
    # AUTO EXTENSION DAYS
    # --------------------------------------------------------

    if (
        (
            "auto extension" in q
            or "auto-extension" in q
            or "automatic bid extension" in q
        )
        and (
            "day" in q
            or "days" in q
            or "extended" in q
        )
    ):
        return "auto_extension_days"

    # --------------------------------------------------------
    # TECHNICAL CLARIFICATION
    # --------------------------------------------------------

    if (
        "technical clarification" in q
        or "technical clarifications" in q
        or "clarification time" in q
    ):
        return "technical_clarification"

    # --------------------------------------------------------
    # PURCHASE PREFERENCE
    # --------------------------------------------------------

    if (
        "purchase preference" in q
        or "make in india" in q
        or "mii" in q
    ):
        return "purchase_preference"

    # --------------------------------------------------------
    # ALLOWED SUPPLIERS
    # --------------------------------------------------------

    if (
        "allowed suppliers" in q
        or "eligible suppliers" in q
        or "who can participate" in q
        or "local suppliers" in q
        or "class 1" in q
        or "class 2" in q
        or "class-i" in q
        or "class-ii" in q
    ):
        return "allowed_suppliers"

    # --------------------------------------------------------
    # DOCUMENT SPECIFICATION
    # --------------------------------------------------------

    if (
        "document specification" in q
        or "document specifications" in q
        or "specification of document" in q
        or "specifications of document" in q
        or "technical specification" in q
        or "technical specifications" in q
        or "product specification" in q
        or "product specifications" in q
        or "item specification" in q
        or "item specifications" in q
        or "specification details" in q
        or "specifications details" in q
    ):
        return "document_specification"

    # --------------------------------------------------------
    # DOCUMENTS REQUIRED
    # --------------------------------------------------------

    if (
        "documents required" in q
        or "document required" in q
        or "required document" in q
        or "required documents" in q
        or "what document" in q
        or "what documents" in q
        or "which document" in q
        or "which documents" in q
        or "seller documents" in q
        or "documents to upload" in q
        or "document to upload" in q
        or "supporting documents" in q
        or (
            ("document" in q or "documents" in q)
            and any(word in q for word in (
                "need", "needed", "upload", "submit", "provide", "require"
            ))
        )
    ):
        return "documents_required"

    # --------------------------------------------------------
    # EXPERIENCE
    # --------------------------------------------------------

    if (
        "experience criteria" in q
        or "experience requirement" in q
        or "past experience" in q
        or "past project experience" in q
        or "project experience" in q
        or "previous experience" in q
        or "how much previous experience" in q
        or "how many years of experience" in q
        or "years of experience" in q
    ):
        return "past_experience"

    # --------------------------------------------------------
    # TURNOVER
    # --------------------------------------------------------

    if (
        "turnover" in q
        or "annual turnover" in q
        or "financial turnover" in q
    ):
        return "turnover"

    # --------------------------------------------------------
    # WARRANTY
    # --------------------------------------------------------

    if "warranty" in q:
        return "warranty"

    # --------------------------------------------------------
    # CERTIFICATES
    # --------------------------------------------------------

    if (
        "certificate" in q
        or "certificates" in q
        or "certification" in q
        or "iso 9001" in q
        or "bis licence" in q
    ):
        return "certificates"

    # --------------------------------------------------------
    # MINISTRY
    # --------------------------------------------------------

    if "ministry" in q:
        return "ministry"

    # --------------------------------------------------------
    # DEPARTMENT
    # --------------------------------------------------------

    if "department" in q:
        return "department"

    # --------------------------------------------------------
    # ORGANISATION
    # --------------------------------------------------------

    if (
        "organisation" in q
        or "organization" in q
    ):
        return "organisation"

    # --------------------------------------------------------
    # OFFICE
    # --------------------------------------------------------

    if "office" in q:
        return "office"

    # --------------------------------------------------------
    # BENEFICIARY
    # --------------------------------------------------------

    if "beneficiary" in q:
        return "beneficiary"

    # --------------------------------------------------------
    # ITEM CATEGORY
    # --------------------------------------------------------

    if (
        "item category" in q
        or "product category" in q
    ):
        return "item_category"

    # --------------------------------------------------------
    # PRODUCT
    # --------------------------------------------------------

    if (
        "product" in q
        or "item being procured" in q
        or "what is being procured" in q
        or "what is procured" in q
        or "procured item" in q
    ):
        return "product"

    # --------------------------------------------------------
    # INSPECTION
    # --------------------------------------------------------

    if "inspection" in q:
        return "inspection"

    # --------------------------------------------------------
    # PRE-BID
    # --------------------------------------------------------

    if (
        "pre bid" in q
        or "pre-bid" in q
        or "prebid" in q
    ):
        return "pre_bid"

    # --------------------------------------------------------
    # PAYMENT (checked before DELIVERY so that "payment terms on
    # delivery" is treated as a payment question)
    # --------------------------------------------------------

    if (
        "payment" in q
        or "payable" in q
        or "paid" in q
        or "treds" in q
        or "advance payment" in q
        or "terms of payment" in q
    ):
        return "payment"

    # --------------------------------------------------------
    # DELIVERY
    # --------------------------------------------------------

    if "delivery" in q:
        return "delivery"

    # --------------------------------------------------------
    # ELIGIBILITY
    # IMPORTANT: keep last
    # --------------------------------------------------------

    if (
        "eligibility" in q
        or "eligible bidder" in q
        or "eligible" in q and ("requirement" in q or "criteria" in q)
        or "qualification requirements" in q
        or "eligibility requirements" in q
        or "qualification criteria" in q
        or "qualification requirement" in q
        or "qualifications" in q
        or "bidder qualification" in q
        or "who is eligible" in q
        or "eligibility criteria" in q
    ):
        return "eligibility"

    return None


# ============================================================
# LOAD CHUNKS
# ============================================================

def load_chunks() -> List[Dict[str, Any]]:
    """Load chunks and refresh the in-memory cache when chunks.json changes.

    This is important when a new tender is uploaded while the API is running:
    the previous implementation cached chunks forever, so the newly uploaded
    tender could exist on disk but remain invisible to retrieval.
    """
    global _CHUNKS, _CHUNKS_MTIME

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"chunks.json not found: {CHUNKS_FILE}")

    current_mtime = CHUNKS_FILE.stat().st_mtime_ns
    if _CHUNKS is not None and _CHUNKS_MTIME == current_mtime:
        return _CHUNKS

    logger.info("Loading tender chunks from %s", CHUNKS_FILE)
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        chunks = data
    elif isinstance(data, dict):
        chunks = data.get("chunks") or data.get("data") or []
    else:
        chunks = []

    valid_chunks = [
        chunk for chunk in chunks
        if isinstance(chunk, dict) and chunk.get("chunk_id")
    ]
    if not valid_chunks:
        raise ValueError(f"No valid chunks found in {CHUNKS_FILE}")

    _CHUNKS = valid_chunks
    _CHUNKS_MTIME = current_mtime
    logger.info("Loaded %d valid chunks from %s", len(_CHUNKS), CHUNKS_FILE)
    return _CHUNKS


# ============================================================
# LOAD MAPPING
# ============================================================

def load_mapping() -> List[Dict[str, Any]]:

    global _MAPPING

    if _MAPPING is not None:
        return _MAPPING

    if not MAPPING_FILE.exists():
        _MAPPING = []
        return _MAPPING

    try:

        with open(
            MAPPING_FILE,
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        if isinstance(data, list):
            _MAPPING = data
        else:
            _MAPPING = []

    except Exception:

        _MAPPING = []

    return _MAPPING


# ============================================================
# JINA QUERY EMBEDDING
# ============================================================

def generate_query_embedding(query: str) -> np.ndarray:
    """Create a normalized Jina query vector matching the document embeddings."""
    api_key = os.getenv("JINA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "JINA_API_KEY is missing. Add it to the project-root .env file "
            "or set it as an environment variable."
        )

    response = requests.post(
        JINA_EMBEDDINGS_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL_NAME,
            "task": "retrieval.query",
            "input": [query],
        },
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        # Avoid printing request headers or the API key.
        raise RuntimeError(
            f"Jina embedding API request failed ({response.status_code}): "
            f"{response.text[:500]}"
        ) from exc

    try:
        payload = response.json()
        vector = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Jina API returned an unexpected embedding response.") from exc

    if vector.ndim != 1 or vector.size != EXPECTED_DIMENSION:
        raise ValueError(
            f"Jina query embedding dimension is {vector.size}; "
            f"expected {EXPECTED_DIMENSION}. Ensure document embeddings and "
            f"the FAISS index were both generated with {MODEL_NAME}."
        )

    # Document vectors were normalized during embedding generation, so normalize
    # the query vector as well. This supports cosine/IP or L2 FAISS indexes.
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("Jina returned a zero-length query embedding.")

    vector = vector / norm
    return np.ascontiguousarray(vector.reshape(1, -1), dtype=np.float32)


# ============================================================
# CHUNK TEXT
# ============================================================

def get_chunk_text(
    chunk: Dict[str, Any],
) -> str:

    text = chunk.get("text")

    if isinstance(text, str):
        return text

    if isinstance(text, dict):

        values = []

        def flatten(value):

            if value is None:
                return

            if isinstance(value, dict):

                for item in value.values():
                    flatten(item)

            elif isinstance(value, list):

                for item in value:
                    flatten(item)

            else:

                values.append(
                    str(value)
                )

        flatten(text)

        return " ".join(values)

    if text is not None:
        return str(text)

    return ""


# ============================================================
# FIELD / VALUE
# ============================================================

def get_field(
    chunk: Dict[str, Any],
) -> str:

    for key in [
        "field",
        "Field",
        "field_name",
    ]:

        value = chunk.get(key)

        if value:
            return str(value).strip()

    metadata = chunk.get(
        "metadata",
        {},
    )

    if isinstance(metadata, dict):

        for key in [
            "field",
            "Field",
            "field_name",
        ]:

            value = metadata.get(key)

            if value:
                return str(value).strip()

    return ""


def get_value(
    chunk: Dict[str, Any],
) -> str:

    for key in [
        "value",
        "Value",
        "field_value",
    ]:

        value = chunk.get(key)

        if value is not None:
            return str(value).strip()

    metadata = chunk.get(
        "metadata",
        {},
    )

    if isinstance(metadata, dict):

        for key in [
            "value",
            "Value",
            "field_value",
        ]:

            value = metadata.get(key)

            if value is not None:
                return str(value).strip()

    return ""


# ============================================================
# INLINE FIELDS
# ============================================================

def extract_inline_fields(
    chunk: Dict[str, Any],
) -> List[Dict[str, str]]:

    text = get_chunk_text(chunk)

    if not text:
        return []

    results = []

    for line in text.replace(
        "\r",
        "\n",
    ).splitlines():

        line = line.strip()

        if not line:
            continue

        if "|" not in line:
            continue

        left, right = line.split(
            "|",
            1,
        )

        left = left.strip()
        right = right.strip()

        if not left or not right:
            continue

        if len(left) > 250:
            continue

        results.append(
            {
                "field": left,
                "value": right,
            }
        )

    return results


# ============================================================
# ALL FIELDS
# ============================================================

def get_all_fields(
    chunk: Dict[str, Any],
) -> List[Dict[str, str]]:

    fields = []

    direct_field = get_field(chunk)
    direct_value = get_value(chunk)

    if direct_field:

        fields.append(
            {
                "field": direct_field,
                "value": direct_value,
            }
        )

    structured = chunk.get(
        "structured_fields"
    )

    if isinstance(
        structured,
        list,
    ):

        for item in structured:

            if not isinstance(
                item,
                dict,
            ):
                continue

            field = str(
                item.get(
                    "field",
                    "",
                )
            ).strip()

            value = str(
                item.get(
                    "value",
                    "",
                )
            ).strip()

            if field:

                fields.append(
                    {
                        "field": field,
                        "value": value,
                    }
                )

    fields.extend(
        extract_inline_fields(
            chunk
        )
    )

    unique = []
    seen = set()

    for item in fields:

        field = str(
            item.get(
                "field",
                "",
            )
        ).strip()

        value = str(
            item.get(
                "value",
                "",
            )
        ).strip()

        key = (
            normalize_text(field),
            normalize_text(value),
        )

        if key in seen:
            continue

        seen.add(key)

        unique.append(
            {
                "field": field,
                "value": value,
            }
        )

    return unique


# ============================================================
# FIELD ALIASES
# ============================================================

FIELD_ALIASES = {

    "emd": [
        "emd amount",
        "earnest money deposit",
        "earnest money deposit amount",
    ],

    "emd_exemption": [
        "emd exemption",
        "exemption from emd",
        "earnest money deposit exemption",
    ],

    "bid_to_ra": [
        "bid to ra enabled",
        "bid to ra",
        "reverse auction enabled",
    ],

    "grievance_contact": [
        "contact details of grievance redressal",
        "grievance redressal contact details",
        "grievance redressal",
    ],

    "start_date": [
        "dated",
        "tender date",
        "document date",
    ],

    "bid_opening": [
        "bid opening date/time",
        "bid opening date",
        "bid opening time",
        "opening date/time",
        "opening date",
        "opening time",
    ],

    "bid_end": [
        "bid end date/time",
        "bid end date",
        "bid end time",
        "bid closing date",
        "bid closing time",
    ],

    "bid_validity": [
        "bid offer validity",
        "bid validity",
        "offer validity",
        "validity of bid",
    ],

    "total_quantity": [
        "total quantity",
        "quantity",
        "quantity required",
        "required quantity",
        "total number of items",
    ],

    "bid_type": [
        "type of bid",
    ],

    "ministry": [
        "ministry/state name",
        "ministry name",
    ],

    "department": [
        "department name",
    ],

    "organisation": [
        "organisation name",
        "organization name",
    ],

    "office": [
        "office name",
    ],

    "item_category": [
        "item category",
    ],

    "turnover": [
        "minimum average annual turnover",
        "minimum average annual financial turnover",
        "average annual turnover",
        "minimum annual turnover",
        "financial turnover",
    ],

    "past_experience": [
        "years of past experience",
        "past experience",
        "experience criteria",
        "years of experience",
        "7 years of past experience required for same/similar service",
        "3 years of past experience required for same/similar service",
    ],

    "auto_extension_count": [
        "number of auto extension count",
        "auto extension count",
    ],

    "auto_extension_days": [
        "number of days for which bid would be auto-extended",
        "number of days for which bid would be auto - extended",
    ],

    "technical_clarification": [
        "time allowed for technical clarifications during technical evaluation",
    ],

    "documents_required": [
        "document required from seller",
        "documents required from seller",
    ],

    "beneficiary": [
        "beneficiary",
        "beneficiary name",
        "beneficiary details",
    ],
}


# ============================================================
# FIELD MATCHING
# ============================================================

def field_matches(
    field: str,
    query_type: str,
) -> bool:

    field_norm = compact_text(field)

    for alias in FIELD_ALIASES.get(
        query_type,
        [],
    ):

        alias_norm = compact_text(
            alias
        )

        if not alias_norm:
            continue

        if field_norm == alias_norm:
            return True

        if alias_norm in field_norm:
            return True

    return False


# ============================================================
# RESULT CREATION
# ============================================================

def make_result(
    chunk: Dict[str, Any],
    score: float = 0.0,
    field: str = "",
    value: str = "",
    match_type: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:

    result = {

        "score": float(score),

        "final_score": float(score),

        "chunk": chunk,

        "chunk_id": chunk.get(
            "chunk_id",
            "",
        ),

        "bid_number": chunk.get(
            "bid_number",
            "",
        ),

        "tender_id": chunk.get(
            "tender_id",
            "",
        ),

        "field": field,

        "value": value,

        "text": get_chunk_text(
            chunk
        ),

        "page_start": chunk.get(
            "page_start"
        ),

        "page_end": chunk.get(
            "page_end"
        ),

        "section_title": chunk.get(
            "section_title"
        ),

        "subsection_title": chunk.get(
            "subsection_title"
        ),

        "match_type": match_type,
    }

    if extra:
        result.update(extra)

    return result


# ============================================================
# FILTER BID
# ============================================================

def filter_by_bid(
    chunks: List[Dict[str, Any]],
    bid_number: Optional[str],
) -> List[Dict[str, Any]]:
    """Return chunks belonging to one bid, normalizing whitespace/case."""
    if not bid_number:
        logger.warning("filter_by_bid received an empty bid number")
        return []

    target = str(bid_number).strip().upper()
    available_bids = {
        str(chunk.get("bid_number", "")).strip().upper()
        for chunk in chunks
        if isinstance(chunk, dict) and chunk.get("bid_number")
    }
    logger.info(
        "Filtering chunks | requested_bid=%s | input_chunks=%d | "
        "requested_bid_present=%s | unique_bids=%d",
        target, len(chunks), target in available_bids, len(available_bids),
    )

    filtered = [
        chunk for chunk in chunks
        if isinstance(chunk, dict)
        and str(chunk.get("bid_number", "")).strip().upper() == target
    ]
    logger.info("Bid filtering complete | bid=%s | matched_chunks=%d", target, len(filtered))
    return filtered



# ============================================================
# EXACT STRUCTURED SEARCH
# ============================================================

def structured_search(
    bid_chunks: List[Dict[str, Any]],
    query_type: Optional[str],
) -> List[Dict[str, Any]]:

    if not query_type:
        return []

    results = []

    for chunk in bid_chunks:

        fields = get_all_fields(
            chunk
        )

        for item in fields:

            field = item.get(
                "field",
                "",
            )

            value = item.get(
                "value",
                "",
            )

            if not field:
                continue

            if not value:
                continue

            if field_matches(
                field,
                query_type,
            ):

                # Strong exact match.
                score = 100.0

                # More exact field names get higher score.
                field_norm = compact_text(
                    field
                )

                if query_type == "bid_opening":

                    if (
                        field_norm
                        == "bid opening date/time"
                    ):
                        score += 20

                elif query_type == "bid_end":

                    if (
                        field_norm
                        == "bid end date/time"
                    ):
                        score += 20

                elif query_type == "bid_validity":

                    if (
                        "bid offer validity"
                        in field_norm
                    ):
                        score += 20

                elif query_type == "emd":

                    if (
                        field_norm
                        == "emd amount"
                    ):
                        score += 20

                elif query_type == "turnover":

                    if (
                        "minimum average annual"
                        in field_norm
                    ):
                        score += 20

                results.append(
                    make_result(
                        chunk=chunk,
                        score=score,
                        field=field,
                        value=value,
                        match_type="structured",
                    )
                )

    # Remove duplicate field/value combinations.
    unique = []
    seen = set()

    for result in results:

        key = (
            result.get("chunk_id"),
            normalize_text(
                result.get("field")
            ),
            normalize_text(
                result.get("value")
            ),
        )

        if key in seen:
            continue

        seen.add(key)
        unique.append(result)

    unique.sort(
        key=lambda x: x.get(
            "score",
            0,
        ),
        reverse=True,
    )

    return unique


# ============================================================
# RAW TEXT QUERY EVIDENCE
# ============================================================

def text_contains(
    chunk: Dict[str, Any],
    phrases: List[str],
) -> bool:

    text = normalize_text(
        get_chunk_text(chunk)
    )

    return any(
        normalize_text(
            phrase
        ) in text
        for phrase in phrases
    )


# ============================================================
# ELIGIBILITY CATEGORIES
# ============================================================

ELIGIBILITY_PHRASES = {

    "experience": [
        "experience criteria",
        "past experience",
        "years of past experience required",
        "experience required",
        "relaxation for years of experience",
        "relaxation from experience criteria",
        "regularly, manufactured and supplied",
        "relevant contracts",
        "delivery acceptance certificates",
        "proof for past experience",
        "project experience",
        "satisfactory performance certificate",
    ],

    "turnover": [
        "minimum average annual turnover",
        "minimum average annual financial turnover",
        "turnover eligibility criteria",
        "relaxation from turnover criteria",
        "bidder turn over criteria",
        "bidder turnover criteria",
        "financial turnover",
    ],

    "financial": [
        "financial standing",
        "financial statement",
        "net worth",
        "positive net worth",
        "under liquidation",
        "court receivership",
        "bankrupt",
    ],

    "registration": [
        "registration / empanelment requirement",
        "contract shall be awarded to only such sellers",
        "registered / empanelled / approved / enlisted",
        "registered with",
        "any drdo lab",
    ],

    "mii": [
        "preference to make in india",
        "make in india",
        "class-i",
        "class-ii",
        "class 1",
        "class 2",
        "local supplier",
        "local content",
        "eligible to bid",
    ],

    "documents": [
        "document required from seller",
        "supporting documents",
        "documents to be submitted",
        "data sheet",
        "certificate",
        "undertaking",
        "proof for past experience",
    ],

    "product": [
        "residual market life",
        "end-of-life",
        "obsolete in the market",
        "product",
        "technical parameters",
    ],
}


def get_eligibility_categories(
    chunk: Dict[str, Any],
) -> List[str]:

    text = normalize_text(
        get_chunk_text(chunk)
    )

    categories = []

    for category, phrases in (
        ELIGIBILITY_PHRASES.items()
    ):

        for phrase in phrases:

            if normalize_text(
                phrase
            ) in text:

                categories.append(
                    category
                )

                break

    return categories


# ============================================================
# ELIGIBILITY SCORE
# ============================================================

def eligibility_score(
    chunk: Dict[str, Any],
) -> Tuple[float, List[str]]:

    text = normalize_text(
        get_chunk_text(chunk)
    )

    categories = []
    score = 0.0

    for category, phrases in (
        ELIGIBILITY_PHRASES.items()
    ):

        matched = False

        for phrase in phrases:

            phrase_norm = normalize_text(
                phrase
            )

            if (
                phrase_norm
                and phrase_norm in text
            ):

                matched = True
                score += 5.0

        if matched:
            categories.append(
                category
            )

    # Stronger evidence.
    if "contract shall be awarded to only such sellers" in text:
        score += 20.0

    if "minimum average annual financial turnover" in text:
        score += 15.0

    if "experience criteria" in text:
        score += 15.0

    if "net worth" in text:
        score += 10.0

    if "residual market life" in text:
        score += 10.0

    if "document required from seller" in text:
        score += 12.0

    if (
        "only class-i and class-ii local suppliers"
        in text
    ):
        score += 15.0

    return (
        score,
        categories,
    )


# ============================================================
# ELIGIBILITY SEARCH
# ============================================================

def eligibility_search(
    bid_chunks: List[Dict[str, Any]],
    top_k: int = ELIGIBILITY_TOP_K,
) -> List[Dict[str, Any]]:

    if not bid_chunks:
        return []

    scored = []

    for chunk in bid_chunks:

        score, categories = (
            eligibility_score(
                chunk
            )
        )

        if score <= 0:
            continue

        scored.append(
            {
                "chunk": chunk,
                "score": score,
                "categories": categories,
            }
        )

    # --------------------------------------------------------
    # First priority:
    # category diversity
    # --------------------------------------------------------

    priority = [
        "experience",
        "turnover",
        "financial",
        "registration",
        "mii",
        "documents",
        "product",
    ]

    selected = []
    selected_ids = set()

    for category in priority:

        candidates = [
            item
            for item in scored
            if (
                category
                in item["categories"]
            )
        ]

        candidates.sort(
            key=lambda x: x["score"],
            reverse=True,
        )

        for item in candidates:

            chunk = item["chunk"]
            chunk_id = chunk.get(
                "chunk_id"
            )

            if chunk_id in selected_ids:
                continue

            selected.append(
                item
            )

            selected_ids.add(
                chunk_id
            )

            break

    # --------------------------------------------------------
    # ALWAYS ADD FIRST-PAGE SUMMARY
    #
    # This is important because the exact:
    # - turnover
    # - past experience
    # - MSE relaxation
    # - startup relaxation
    # - quantity
    # values are often on the first page.
    # --------------------------------------------------------

    first_page_candidates = []

    for item in scored:

        chunk = item["chunk"]

        page_start = chunk.get(
            "page_start"
        )

        chunk_id = str(
            chunk.get(
                "chunk_id",
                ""
            )
        )

        if (
            page_start == 1
            or "_chunk_00000" in chunk_id
        ):

            first_page_candidates.append(
                item
            )

    first_page_candidates.sort(
        key=lambda x: x["score"],
        reverse=True,
    )

    for item in first_page_candidates:

        chunk_id = item["chunk"].get(
            "chunk_id"
        )

        if chunk_id in selected_ids:
            continue

        selected.append(
            item
        )

        selected_ids.add(
            chunk_id
        )

        break

    # --------------------------------------------------------
    # Fill remaining slots.
    # --------------------------------------------------------

    scored.sort(
        key=lambda x: x["score"],
        reverse=True,
    )

    for item in scored:

        if len(selected) >= top_k:
            break

        chunk_id = item["chunk"].get(
            "chunk_id"
        )

        if chunk_id in selected_ids:
            continue

        selected.append(
            item
        )

        selected_ids.add(
            chunk_id
        )

    # --------------------------------------------------------
    # Convert to results.
    # --------------------------------------------------------

    results = []

    for item in selected:

        chunk = item["chunk"]

        results.append(
            make_result(
                chunk=chunk,
                score=item["score"],
                match_type="eligibility",
                extra={
                    "eligibility_categories":
                        item["categories"]
                },
            )
        )

    return results[:top_k]


# ============================================================
# SEMANTIC SEARCH
# ============================================================

def semantic_search(
    query: str,
    all_chunks: List[Dict[str, Any]],
    bid_chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Retrieve semantically similar chunks from ChromaDB for the selected bid."""
    if not bid_chunks:
        return []

    # Use the selected tender as a database-side filter. This avoids retrieving
    # globally similar chunks and then accidentally missing the relevant tender.
    bid_number = str(bid_chunks[0].get("bid_number") or "").strip().upper()
    if not bid_number:
        logger.warning("Cannot run ChromaDB semantic search: bid_number is missing")
        return []

    collection = get_chroma_collection()
    where_filter = {"bid_number": bid_number}
    matching_count = len(
        collection.get(where=where_filter, include=[])["ids"]
    )
    if matching_count == 0:
        logger.warning(
            "No ChromaDB records found for bid=%s. Confirm this tender's chunks have been "
            "inserted into ChromaDB by the ingestion pipeline.",
            bid_number,
        )
        return []

    query_vector = generate_query_embedding(query)
    query_embedding = query_vector.reshape(-1).astype(np.float32, copy=False).tolist()
    search_k = min(max(SEMANTIC_SEARCH_K, TOP_K * 10), matching_count)

    response = collection.query(
        query_embeddings=[query_embedding],
        n_results=search_k,
        where=where_filter,
        include=["distances", "documents", "metadatas"],
    )

    returned_ids = (response.get("ids") or [[]])[0]
    returned_distances = (response.get("distances") or [[]])[0]

    # Keep the application's existing result structure and original chunk text.
    chunk_by_id = {chunk.get("chunk_id"): chunk for chunk in all_chunks}
    allowed_ids = {chunk.get("chunk_id") for chunk in bid_chunks}
    results: List[Dict[str, Any]] = []

    for chunk_id, distance in zip(returned_ids, returned_distances):
        if chunk_id not in allowed_ids:
            continue
        chunk = chunk_by_id.get(chunk_id)
        if not chunk:
            logger.warning("ChromaDB returned chunk_id=%s, but it is absent from chunks.json", chunk_id)
            continue

        # ChromaDB cosine distance is lower for better matches. Convert to a
        # cosine-similarity-style score so higher scores remain better, as before.
        score = 1.0 - float(distance)
        results.append(
            make_result(
                chunk=chunk,
                score=score,
                match_type="semantic",
            )
        )
        if len(results) >= TOP_K:
            break

    logger.info(
        "ChromaDB semantic search | bid=%s | matching_records=%d | results=%d",
        bid_number, matching_count, len(results),
    )
    return results


# ============================================================
# MAIN RETRIEVE
# ============================================================

# ============================================================
# KEYWORD CONTEXT SCORING (payment terms / pre-bid meeting)
# ============================================================

# "pre-bid", "pre bid", "pre - bid", "Pre–Bid" (any dash), "prebid"
PRE_BID_PATTERN = re.compile(
    r"pre[\s\-\u2010-\u2015_.]*bid",
    flags=re.IGNORECASE,
)
PRE_BID_STRONG_PATTERN = re.compile(
    r"pre[\s\-\u2010-\u2015_.]*bid[\s\-\u2010-\u2015_.()s]{0,12}"
    r"(date|m\s*ee\s*t\s*ing|conference|venue|detail|time|discussion)",
    flags=re.IGNORECASE,
)

PRE_BID_DATE_HEADER = re.compile(
    r"pre[\s\-\u2010-\u2015_.]*bid"
    r"(?:\s*m\s*ee\s*t\s*ing|\s*conference)?"
    r"\s*(?:date|time|venue)\s*(?:(?:and|&|/)?\s*(?:time|venue|date))?",
    flags=re.IGNORECASE,
)
PRE_BID_DATETIME = re.compile(
    r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?",
)

PAYMENT_STRONG_TERMS = (
    "payment timeline", "payment terms", "terms of payment",
    "payment schedule", "payment conditions", "mode of payment",
    "treds", "payments shall be made", "payment shall be made",
)


_STANDALONE_DATETIME_LINE = re.compile(
    r"(?m)^[ \t|]*(\d{1,2}[-/]\d{1,2}[-/]\d{4}(?:[ \t]+\d{1,2}:\d{2}(?::\d{2})?(?:[ \t]*[AaPp][Mm])?)?)[ \t|]*$"
)


def _clean_heading_text(value: Any) -> str:
    """Strip OCR garbage / numbering from a heading used as a venue."""
    text = str(value or "")
    text = re.sub(r"[^\x20-\x7E]", " ", text)          # garbled non-ASCII
    text = re.sub(r"^[\s\d.\-)(\[\]<>'\"/|:]+", "", text)  # leading junk / numbering
    return re.sub(r"\s+", " ", text).strip(" |:-")


def extract_prebid_details(bid_chunks: List[Dict[str, Any]]) -> Dict[str, str]:
    """Pre-bid date/time and venue for tenders where the pre-bid table was
    split by section detection:

      * the header ("Pre-Bid Date and Time / Pre-Bid Venue") became the
        subsection title of the following chunks,
      * the date is a standalone line at the end of one of those chunks,
      * the venue became the subsection title of the chunk right after them.
    """
    def heading(chunk):
        return " ".join(
            str(chunk.get(k, "") or "")
            for k in ("section_title", "subsection_title", "field")
        )

    pre_idx = [
        i for i, c in enumerate(bid_chunks)
        if PRE_BID_PATTERN.search(heading(c))
    ]
    if not pre_idx:
        return {}

    details: Dict[str, str] = {}

    # Date/time: standalone date line inside the pre-bid chunks.
    for i in pre_idx:
        text = get_chunk_text(bid_chunks[i])
        matches = _STANDALONE_DATETIME_LINE.findall(text)
        if matches:
            details["date_time"] = re.sub(r"\s+", " ", matches[0]).strip()
            details["date_chunk_id"] = bid_chunks[i].get("chunk_id", "")
            break

    # Venue: the heading of the first chunk after the pre-bid block.
    last = pre_idx[-1]
    for j in range(last + 1, min(last + 3, len(bid_chunks))):
        title = _clean_heading_text(bid_chunks[j].get("subsection_title"))
        if (
            2 <= len(title) <= 100
            and re.search(r"[A-Za-z]{2}", title)
            and not PRE_BID_PATTERN.search(title)
            and "venue" not in title.lower()
        ):
            details["venue"] = title
            details["venue_chunk_id"] = bid_chunks[j].get("chunk_id", "")
            break

    return details


def keyword_context_score(
    chunk: Dict[str, Any],
    query_type: str,
) -> float:
    """Score a chunk for payment / pre-bid questions (0 = not relevant).

    The chunk text, its section / subsection titles and its field names are
    all checked, because the label (e.g. "Pre Bid Detail(s)") is often the
    section title and not part of the table text.
    """
    chunk_text = get_chunk_text(chunk)

    heading_text = " ".join(
        str(chunk.get(key, "") or "")
        for key in ("section_title", "subsection_title", "field")
    )

    try:
        field_names = " ".join(
            str(item.get("field", ""))
            for item in get_all_fields(chunk)
        )
    except Exception:
        field_names = ""

    searchable = f"{heading_text} {field_names} {chunk_text}"

    if query_type == "pre_bid":
        if PRE_BID_STRONG_PATTERN.search(chunk_text):
            return 120.0
        if PRE_BID_PATTERN.search(chunk_text):
            return 60.0
        # Only the heading / field name mentions pre-bid: weak signal, so
        # unrelated tables on the same page do not crowd out the real text.
        if PRE_BID_PATTERN.search(f"{heading_text} {field_names}"):
            return 30.0
        return 0.0

    if query_type == "payment":
        normalized = normalize_text(searchable)
        if any(term in normalized for term in PAYMENT_STRONG_TERMS):
            return 120.0
        if "payment" in normalized:
            return 60.0
        return 0.0

    return 0.0


def retrieve(
    query: str,
    selected_bid_number: Optional[str] = None,
) -> List[Dict[str, Any]]:

    query = str(
        query
    ).strip()

    if not query:
        return []

    # --------------------------------------------------------
    # BID
    # --------------------------------------------------------

    # The tender selected in the UI is the scope for this request.
    # Fall back to a bid number written in the question for CLI/backward compatibility.
    bid_number = None
    if selected_bid_number:
        selected_match = re.search(
            r"\bGEM/\d{4}/B/\d+\b",
            str(selected_bid_number).strip(),
            flags=re.IGNORECASE,
        )
        if selected_match:
            bid_number = selected_match.group(0).upper()

    if not bid_number:
        bid_number = detect_bid_number(query)

    if not bid_number:
        print("No selected tender or bid number detected.")
        return []

    # --------------------------------------------------------
    # QUERY TYPE
    # --------------------------------------------------------

    query_type = detect_query_type(
        query
    )

    if query_type is None:
        q = normalize_text(query)
        tender_terms = (
            "tender", "bid", "bidder", "seller", "buyer", "gem/",
            "eligibility", "qualification", "turnover", "experience",
            "emd", "earnest money", "warranty", "delivery", "payment",
            "pre bid", "pre-bid", "prebid",
            "inspection", "certificate", "documents", "purchase preference",
            "local supplier", "reverse auction", "submission deadline",
            "beneficiary", "product", "item category", "department",
            "ministry", "organisation", "organization", "office", "contract",
            "performance security", "e-pbg", "mse", "startup",
            "specification", "specifications", "technical specification",
            "product specification","item specification","document specification"
        )
        if not any(term in q for term in tender_terms):
            print("Query is not tender-related; returning no results.")
            return []

    print(
        f"Detected Bid       : {bid_number}"
    )

    print(
        f"Detected Query Type: {query_type}"
    )
    logger.info("Detected bid=%s query_type=%s", bid_number, query_type)

    # --------------------------------------------------------
    # CHUNKS
    # --------------------------------------------------------

    chunks = load_chunks()

    print(
        f"[DEBUG] Loaded chunks: {len(chunks)}"
    )

    print(
        f"[DEBUG] Selected bid: {bid_number}"
    )

    print(
        f"[DEBUG] Cached chunks object: {id(chunks)}"
    )

    bid_chunks = filter_by_bid(
        chunks,
        bid_number,
    )

    print(
        f"[DEBUG] Matched chunks: {len(bid_chunks)}"
    )

    print(
        f"Bid chunks          : {len(bid_chunks)}"
    )
    logger.info("Found %d chunks for bid %s", len(bid_chunks), bid_number)

    if not bid_chunks:
        logger.warning("No chunks found for selected bid %s", bid_number)
        return []

    # --------------------------------------------------------
    # START DATE: this tender template prints "Dated: DD-MM-YYYY"
    # in the page header instead of a field named "Start Date".
    # Search only chunks belonging to the requested bid.
    # --------------------------------------------------------

    if query_type == "start_date":
        date_results = []
        for chunk in bid_chunks:
            text = get_chunk_text(chunk)
            match = re.search(
                r"\bDated\s*:\s*(\d{2}-\d{2}-\d{4})",
                text,
                flags=re.IGNORECASE,
            )
            if match:
                date_results.append(
                    make_result(
                        chunk=chunk,
                        score=120.0,
                        field="Dated",
                        value=match.group(1),
                        match_type="header_date",
                    )
                )
        if date_results:
            return date_results[:TOP_K]

    # --------------------------------------------------------
    # EMD EXEMPTION CONTEXT
    # --------------------------------------------------------

    if query_type == "emd_exemption":
        emd_results = []
        for chunk in bid_chunks:
            text = get_chunk_text(chunk)
            if re.search(r"EMD\s*(?:Detail|Exemption)", text, flags=re.IGNORECASE):
                emd_results.append(
                    make_result(
                        chunk=chunk,
                        score=115.0,
                        field="EMD Detail",
                        value="",
                        match_type="emd_detail_context",
                    )
                )
        if emd_results:
            return emd_results[:TOP_K]

    # --------------------------------------------------------
    # ELIGIBILITY
    # --------------------------------------------------------

    if query_type == "eligibility":

        results = eligibility_search(
            bid_chunks,
            top_k=max(ELIGIBILITY_TOP_K, 24),
        )

        # Add relevant tender chunks that use alternate/OCR-noisy wording.
        # The category scorer intentionally uses a finite phrase list, so this
        # second pass prevents valid eligibility clauses from being dropped.
        eligibility_terms = (
            "years of past experience required",
            "minimum average annual turnover",
            "turnover eligibility criteria",
            "relaxation for years of experience",
            "relaxation from experience criteria",
            "relaxation from turnover criteria",
            "mse relaxation",
            "startup relaxation",
            "document required from seller",
            "supporting documents to prove",
            "eligibility criteria",
            "eligible to bid",
            "quality and technical specifications",
            "financial standing",
            "net worth",
            "registration / empanelment requirement",
            "purchase preference to micro and small enterprises",
            "land border",
        )
        existing_ids = {
            str(result.get("chunk_id") or result.get("chunk", {}).get("chunk_id") or "")
            for result in results
        }
        for chunk in bid_chunks:
            text = normalize_text(get_chunk_text(chunk))
            chunk_id = str(chunk.get("chunk_id") or "")
            if chunk_id in existing_ids:
                continue
            if any(normalize_text(term) in text for term in eligibility_terms):
                results.append(
                    make_result(
                        chunk=chunk,
                        score=1.0,
                        match_type="eligibility_text_fallback",
                        extra={"eligibility_categories": ["raw_text_fallback"]},
                    )
                )
                existing_ids.add(chunk_id)

        # Fallback: some GeM/OCR tenders keep eligibility data in the
        # first-page table but the category scorer may not recognize the
        # noisy OCR field labels. Never discard those chunks for an
        # eligibility question when the selected bid has matching content.
        if not results:
            eligibility_terms = (
                "past experience",
                "years of past experience required",
                "experience required",
                "experience criteria",
                "relaxation from experience criteria",
                "minimum average annual turnover",
                "turnover eligibility criteria",
                "relaxation from turnover criteria",
                "mse relaxation",
                "startup relaxation",
                "relaxation for years of experience",
                "document required from seller",
                "supporting documents to prove",
                "eligibility criteria",
                "eligible to bid",
                "qualification criteria",
                "quality and technical specifications",
                "financial standing",
                "net worth",
                "registration / empanelment requirement",
                "land border",
                "purchase preference to micro and small enterprises",
            )
            fallback_chunks = []
            for chunk in bid_chunks:
                text = normalize_text(get_chunk_text(chunk))
                if any(normalize_text(term) in text for term in eligibility_terms):
                    fallback_chunks.append(chunk)
            results = [
                make_result(
                    chunk=chunk,
                    score=1.0,
                    match_type="eligibility_text_fallback",
                    extra={"eligibility_categories": ["raw_text_fallback"]},
                )
                for chunk in fallback_chunks[:max(ELIGIBILITY_TOP_K, 8)]
            ]

        print(
            "Retrieval mode      : "
            "ELIGIBILITY STRUCTURED"
        )
        logger.info("Eligibility retrieval returned %d results for bid %s", len(results), bid_number)

        for result in results:

            print(
                "  "
                f"score={result.get('score')} "
                f"chunk={result.get('chunk_id')} "
                f"categories="
                f"{result.get('eligibility_categories')}"
            )

        return results

    # --------------------------------------------------------
    # BENEFICIARY
    # --------------------------------------------------------

    if query_type == "beneficiary":

        beneficiary_results = []

        for chunk in bid_chunks:

            text = str(
                chunk.get("text", "")
            )

            subsection = str(
                chunk.get("subsection_title", "")
            )

            section = str(
                chunk.get("section_title", "")
            )

            combined = (
                text
                + " "
                + subsection
                + " "
                + section
            ).lower()

            if any(
                keyword in combined
                for keyword in [
                    "beneficiary",
                    "director",
                    "payment",
                    "emd",
                    "address",
                ]
            ):
                beneficiary_results.append(
                    make_result(
                        chunk=chunk,
                        score=90.0,
                        match_type="beneficiary_search",
                    )
                )

        print(
            "Retrieval mode      : "
            "BENEFICIARY SEARCH"
        )

        return beneficiary_results

    # --------------------------------------------------------
    # DOCUMENTS REQUIRED: collect both the generic seller checklist and
    # detailed ATC / bid-submission / post-dispatch requirements. These
    # requirements are often on later pages and are not represented as
    # structured fields, so semantic top-K alone can miss them.
    # --------------------------------------------------------

    if query_type == "documents_required":
        document_results = []
        seen_document_chunks = set()

        document_terms = (
            "document", "documents", "submit", "submitted", "submission",
            "upload", "uploaded", "bidder", "along with the bid",
            "buyer added", "specific atc", "annexure", "declaration",
            "undertaking", "invoice", "bank details", "e-invoice",
            "test certificate", "payment", "dispatch", "dispatching",
            "udyam", "make in india", "experience / turnover",
        )

        for chunk in bid_chunks:
            chunk_text = get_chunk_text(chunk)
            normalized_chunk = normalize_text(chunk_text)
            section_text = normalize_text(
                str(chunk.get("section_title", "")) + " " +
                str(chunk.get("subsection_title", ""))
            )
            if not any(term in normalized_chunk or term in section_text
                       for term in document_terms):
                continue

            chunk_id = chunk.get("chunk_id")
            if chunk_id and chunk_id in seen_document_chunks:
                continue
            if chunk_id:
                seen_document_chunks.add(chunk_id)

            score = 80.0
            if any(term in normalized_chunk for term in (
                "documents to be submitted", "documents to be submitted by",
                "along with the bid", "buyer added bid specific",
                "buyer added specific atc", "documents related to payment",
                "immediately after dispatch", "original invoice",
                "test certificate", "make in india", "udyam registration",
            )):
                score += 35.0
            if "document required from seller" in normalized_chunk or                "documents required from seller" in normalized_chunk:
                score += 20.0

            document_results.append(make_result(
                chunk=chunk,
                score=score,
                field="documents_required_context",
                value=chunk_text,
                match_type="documents_required_context",
            ))

        # Keep the generic structured checklist as well as detailed ATC text.
        document_results.sort(key=lambda item: item.get("score", 0), reverse=True)
        if document_results:
            print("Retrieval mode      : DOCUMENT REQUIREMENTS (generic + detailed ATC)")
            logger.info(
                "Document requirements retrieval returned %d chunks for bid=%s",
                len(document_results), bid_number,
            )
            return document_results[:max(TOP_K, 20)]

    # --------------------------------------------------------
    # PAYMENT TERMS and PRE-BID MEETING: collect the chunks that really
    # contain these details. Semantic top-K can miss them because the
    # relevant rows sit inside long pages about other topics.
    # --------------------------------------------------------

    if query_type in ("payment", "pre_bid"):
        keyword_results = []
        seen_keyword_chunks = set()
        match_label = (
            "payment_terms_context"
            if query_type == "payment"
            else "pre_bid_context"
        )

        for chunk in bid_chunks:
            score = keyword_context_score(chunk, query_type)
            if not score:
                continue

            chunk_text = get_chunk_text(chunk)
            chunk_id = chunk.get("chunk_id")
            if chunk_id and chunk_id in seen_keyword_chunks:
                continue
            if chunk_id:
                seen_keyword_chunks.add(chunk_id)

            keyword_results.append(make_result(
                chunk=chunk,
                score=score,
                field=match_label,
                value=chunk_text,
                match_type=match_label,
            ))

        # Pre-bid table: the header row ("Pre-Bid Date and Time | Pre-Bid
        # Venue") can end one chunk while the values row (date, venue) starts
        # the next one. Add the following chunk so the values are available.
        if query_type == "pre_bid":
            position = {
                c.get("chunk_id"): i
                for i, c in enumerate(bid_chunks)
                if c.get("chunk_id")
            }
            by_id = {
                item.get("chunk_id"): item
                for item in keyword_results
                if item.get("chunk_id")
            }

            for chunk in bid_chunks:
                text = get_chunk_text(chunk)
                header = PRE_BID_DATE_HEADER.search(text)
                if not header:
                    continue

                # The chunk holding the "Pre-Bid Date and Time" header always
                # ranks first so it can never be cut by the result limit.
                header_item = by_id.get(chunk.get("chunk_id"))
                if header_item is not None:
                    header_item["score"] = 150.0
                    header_item["final_score"] = 150.0

                if PRE_BID_DATETIME.search(text[header.end():]):
                    continue  # the values row is in the same chunk

                index = position.get(chunk.get("chunk_id"))
                if index is None:
                    continue

                # The values row (date, venue) may start the next chunk, or
                # come a little later when a page break / empty rows sit
                # between them, so take the next three chunks.
                for offset in (1, 2, 3):
                    if index + offset >= len(bid_chunks):
                        break
                    neighbour = bid_chunks[index + offset]
                    neighbour_id = neighbour.get("chunk_id")
                    neighbour_score = 140.0 if offset == 1 else 130.0
                    if neighbour_id and neighbour_id in by_id:
                        item = by_id[neighbour_id]
                        item["pre_bid_value_chunk"] = True
                        item["score"] = max(item.get("score", 0), neighbour_score)
                        item["final_score"] = item["score"]
                        continue
                    neighbour_text = get_chunk_text(neighbour)
                    new_item = make_result(
                        chunk=neighbour,
                        score=neighbour_score,
                        field=match_label,
                        value=neighbour_text,
                        match_type=match_label,
                        extra={"pre_bid_value_chunk": True},
                    )
                    keyword_results.append(new_item)
                    if neighbour_id:
                        seen_keyword_chunks.add(neighbour_id)
                        by_id[neighbour_id] = new_item

        # ---- FALLBACK: date/time + venue wherever they are in the tender ----
        # The meeting description and the date/venue table are on different
        # pages. If the header-based lookup above did not bring a chunk that
        # contains a date, search every chunk of this bid for a pre-bid date
        # or venue and add those chunks too.
        if query_type == "pre_bid":
            have_date = any(
                PRE_BID_DATETIME.search(item.get("text", "") or "")
                and PRE_BID_PATTERN.search(item.get("text", "") or "")
                for item in keyword_results
            ) or any(item.get("pre_bid_value_chunk") for item in keyword_results)

            if not have_date:
                already = {i.get("chunk_id") for i in keyword_results}
                for chunk in bid_chunks:
                    cid = chunk.get("chunk_id")
                    if cid in already:
                        continue
                    text = get_chunk_text(chunk)
                    fields_text = " ".join(
                        f"{f.get('field', '')} {f.get('value', '')}"
                        for f in get_all_fields(chunk)
                    )
                    blob = f"{text} {fields_text}"
                    near = re.search(
                        PRE_BID_PATTERN.pattern + r".{0,200}?" + PRE_BID_DATETIME.pattern,
                        blob, flags=re.IGNORECASE | re.DOTALL,
                    ) or re.search(
                        PRE_BID_PATTERN.pattern + r"[\s\-_.]*venue",
                        blob, flags=re.IGNORECASE,
                    )
                    if not near:
                        continue
                    keyword_results.append(make_result(
                        chunk=chunk,
                        score=145.0,
                        field=match_label,
                        value=text,
                        match_type=match_label,
                        extra={"pre_bid_value_chunk": True},
                    ))
                    already.add(cid)
                    logger.info("Pre-bid fallback added chunk %s", cid)

        keyword_results.sort(key=lambda item: item.get("score", 0), reverse=True)

        if query_type == "pre_bid" and keyword_results:
            try:
                prebid_details = extract_prebid_details(bid_chunks)
            except Exception:
                logger.exception("extract_prebid_details failed")
                prebid_details = {}
            if prebid_details:
                keyword_results[0]["pre_bid_details"] = prebid_details
                logger.info("Pre-bid details extracted: %s", prebid_details)

        if keyword_results:
            print(f"Retrieval mode      : KEYWORD ({query_type})")
            logger.info(
                "Keyword retrieval for %s returned %d chunks for bid=%s",
                query_type, len(keyword_results), bid_number,
            )
            return keyword_results[:max(TOP_K, 12)]

    # --------------------------------------------------------
    # EXACT STRUCTURED SEARCH
    # --------------------------------------------------------

    exact_results = structured_search(
        bid_chunks,
        query_type,
    )

    if exact_results:

        print(
            "Retrieval mode      : "
            "EXACT STRUCTURED"
        )
        logger.info(
            "Exact structured retrieval returned %d results (query_type=%s, bid=%s)",
            len(exact_results[:TOP_K]), query_type, bid_number
        )

        return exact_results[:TOP_K]

    # --------------------------------------------------------
    # SEMANTIC SEARCH
    # --------------------------------------------------------

    print(
        "Retrieval mode      : SEMANTIC"
    )
    logger.info("Using semantic retrieval for bid=%s query_type=%s", bid_number, query_type)

    try:
        results = semantic_search(
            query=query,
            all_chunks=chunks,
            bid_chunks=bid_chunks,
        )
        logger.info("Semantic retrieval completed with %d results for bid %s", len(results), bid_number)
        return results
    except Exception:
        logger.exception("Semantic retrieval failed for bid=%s query_type=%s", bid_number, query_type)
        raise


# ============================================================
# DEBUG MAIN
# ============================================================

def main():

    print("=" * 80)
    print("TENDER HYBRID RETRIEVER")
    print("=" * 80)

    while True:

        try:

            question = input(
                "\nQuestion: "
            ).strip()

        except (
            EOFError,
            KeyboardInterrupt,
        ):

            print(
                "\nExiting..."
            )

            break

        if not question:
            break

        results = retrieve(
            question
        )

        print()
        print(
            f"Results: {len(results)}"
        )

        for index, result in enumerate(
            results,
            1,
        ):

            chunk = result.get(
                "chunk",
                {},
            )

            print()
            print(
                "-" * 80
            )

            print(
                "Rank:",
                index,
            )

            print(
                "Score:",
                result.get(
                    "score"
                ),
            )

            print(
                "Field:",
                result.get(
                    "field"
                ),
            )

            print(
                "Value:",
                result.get(
                    "value"
                ),
            )

            print(
                "Bid:",
                result.get(
                    "bid_number"
                ),
            )

            print(
                "Pages:",
                chunk.get(
                    "page_start"
                ),
                "-",
                chunk.get(
                    "page_end"
                ),
            )

            print(
                "Chunk:",
                result.get(
                    "chunk_id"
                ),
            )

            if result.get(
                "eligibility_categories"
            ):

                print(
                    "Categories:",
                    result.get(
                        "eligibility_categories"
                    ),
                )

            print(
                "\nText:"
            )

            print(
                get_chunk_text(
                    chunk
                )
            )


if __name__ == "__main__":
    main()