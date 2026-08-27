from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
from sentence_transformers import SentenceTransformer


# ============================================================
# PATHS
# ============================================================

def find_project_root() -> Path:
    env_root = os.getenv("TENDER_PROJECT_ROOT")

    if env_root:
        return Path(env_root).expanduser().resolve()

    here = Path(__file__).resolve()

    for parent in [here.parent, *here.parents]:
        if (parent / "data").exists() and (parent / "src").exists():
            return parent

    return here.parents[2]


ROOT_DIR = find_project_root()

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

FAISS_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "vector_store"
    / "faiss.index"
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Exact/structured questions
TOP_K = 5

# Broad questions need several chunks
BROAD_TOP_K = 6

# Number of FAISS candidates
FAISS_TOP_K = 30


# ============================================================
# QUERY TYPES
# ============================================================

STRUCTURED_QUERY_TYPES = {
    "bid_validity",
    "bid_end_date",
    "bid_opening_date",
    "total_quantity",
    "emd",
    "turnover",
    "experience",
    "delivery",
}


BROAD_QUERY_TYPES = {
    "eligibility",
    "documents_required",
    "technical_requirements",
    "financial_requirements",
}


# ============================================================
# QUERY ALIASES
# ============================================================

FIELD_ALIASES = {

    "bid_validity": [
        "bid offer validity",
        "bid validity",
        "offer validity",
        "validity of bid",
        "validity of the bid",
        "bid validity period",
    ],

    "bid_end_date": [
        "bid end date",
        "bid end date time",
        "bid closing date",
        "submission deadline",
        "bid submission deadline",
    ],

    "bid_opening_date": [
        "bid opening date",
        "bid opening date time",
        "opening date",
        "opening date time",
    ],

    "total_quantity": [
        "total quantity",
        "quantity required",
        "required quantity",
    ],

    "emd": [
        "emd amount",
        "earnest money deposit",
        "earnest money deposit amount",
    ],

    "turnover": [
        "minimum average annual turnover",
        "minimum average annual financial turnover",
        "average annual turnover",
        "minimum annual turnover",
        "financial turnover",
        "bidder turnover",
        "turnover requirement",
    ],

    "experience": [
        "years of past experience",
        "past experience",
        "experience criteria",
        "years of experience",
        "experience requirement",
    ],

    "delivery": [
        "delivery period",
        "delivery schedule",
        "time of delivery",
        "delivery time",
    ],

    "eligibility": [
        "eligibility criteria",
        "eligibility requirements",
        "bidder eligibility",
        "eligible bidder",
        "qualification criteria",
        "bidder qualifications",
        "qualifications required",
        "requirements to participate",
        "requirements for bidder",
        "bidder requirements",
        "who is eligible",
        "who can participate",
    ],

    "documents_required": [
        "documents required",
        "required documents",
        "documents to submit",
        "documents to be submitted",
        "documents required from seller",
        "documents required from bidder",
        "supporting documents",
        "submission documents",
        "documents needed",
        "what documents are required",
        "which documents are required",
        "what documents must be submitted",
    ],

    "technical_requirements": [
        "technical requirements",
        "technical criteria",
        "technical qualification",
        "technical qualifications",
        "technical capabilities",
        "technical specifications",
        "technical eligibility",
        "technical conditions",
    ],

    "financial_requirements": [
        "financial requirements",
        "financial criteria",
        "financial qualification",
        "financial qualifications",
        "financial capabilities",
        "financial eligibility",
        "financial conditions",
    ],
}


# ============================================================
# BROAD QUERY EVIDENCE
# ============================================================

BROAD_EVIDENCE = {

    "eligibility": {

        "experience": [
            "experience criteria",
            "past experience",
            "years of past experience",
            "same or similar",
            "same or similar category",
            "same or similar service",
            "same or similar product",
            "three years",
            "3 years",
            "preceding 3 financial years",
            "orders of at least",
            "single order",
            "two orders",
            "three orders",
            "executed project",
            "satisfactory performance",
            "satisfactory performance certificate",
        ],

        "financial": [
            "bidder turnover",
            "minimum average annual turnover",
            "minimum average annual financial turnover",
            "financial turnover",
            "turnover criteria",
            "audited balance sheet",
            "chartered accountant",
            "financial standing",
            "not under liquidation",
            "not bankrupt",
            "bankruptcy",
            "court receivership",
            "net worth",
        ],

        "certification": [
            "iso 9001",
            "certificate",
            "certificates",
            "test certificate",
            "test report",
            "bis licence",
            "type test certificate",
            "approval certificate",
            "approval certificates",
        ],

        "compliance": [
            "eligible to bid",
            "eligible to participate",
            "bidder shall",
            "bidder must",
            "bidder is required",
            "liable to be rejected",
            "compliance",
            "undertaking",
        ],
    },

    "documents_required": {

        "seller_documents": [
            "document required from seller",
            "documents required from seller",
            "experience criteria",
            "bidder turnover",
            "certificate",
            "additional doc",
            "compliance of boq specification",
        ],

        "supporting": [
            "supporting document",
            "supporting documents",
            "proof",
            "documentary evidence",
            "audited balance sheet",
            "chartered accountant",
            "performance certificate",
            "test report",
            "undertaking",
        ],

        "submission": [
            "uploaded with bid",
            "upload with bid",
            "submit along with bid",
            "submitted along with bid",
            "to be uploaded",
            "shall upload",
            "must upload",
        ],
    },

    "technical_requirements": {

        "technical": [
            "technical requirements",
            "technical specification",
            "technical specifications",
            "technical criteria",
            "technical parameters",
            "technical compliance",
            "compatibility",
            "testing",
            "as per specification document",
        ],

        "certification": [
            "certificate",
            "test certificate",
            "test report",
            "iso 9001",
            "bis licence",
            "approval certificate",
        ],
    },

    "financial_requirements": {

        "turnover": [
            "turnover",
            "minimum average annual financial turnover",
            "minimum average annual turnover",
            "audited balance sheet",
        ],

        "financial_status": [
            "financial standing",
            "not under liquidation",
            "not bankrupt",
            "court receivership",
            "net worth",
        ],

        "security": [
            "emd",
            "emd amount",
            "performance security",
            "epbg",
        ],
    },
}


# ============================================================
# NORMALIZATION
# ============================================================

def normalize(text: Any) -> str:

    if text is None:
        return ""

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text,
    )

    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


# ============================================================
# QUERY TYPE DETECTION
# ============================================================

def detect_query_type(
    query: str,
) -> Optional[str]:

    q = normalize(query)

    aliases = []

    for query_type, values in FIELD_ALIASES.items():

        for value in values:

            normalized = normalize(value)

            aliases.append(
                (
                    len(normalized),
                    query_type,
                    normalized,
                )
            )

    # Longer/specific phrases first
    aliases.sort(
        reverse=True
    )

    for _, query_type, alias in aliases:

        if alias and alias in q:
            return query_type

    patterns = {

        "eligibility": [
            r"\beligibil",
            r"\bqualification\b",
            r"\bqualifications\b",
            r"\bqualify\b",
            r"\bqualified\b",
            r"\bwho can participate\b",
            r"\bwho is eligible\b",
        ],

        "documents_required": [
            r"\bwhat documents?\b",
            r"\bwhich documents?\b",
            r"\bdocuments?\s+(do i|does|must|should)\b",
            r"\bwhat .* submit\b",
            r"\bwhat .* upload\b",
        ],

        "technical_requirements": [
            r"\btechnical requirements?\b",
            r"\btechnical criteria\b",
            r"\btechnical qualification\b",
            r"\btechnical specifications?\b",
        ],

        "financial_requirements": [
            r"\bfinancial requirements?\b",
            r"\bfinancial criteria\b",
            r"\bfinancial qualification\b",
            r"\bfinancial capabilities?\b",
        ],
    }

    for query_type, query_patterns in patterns.items():

        for pattern in query_patterns:

            if re.search(
                pattern,
                q,
            ):
                return query_type

    return None


# ============================================================
# BID NUMBER DETECTION
# ============================================================

def detect_bid_number(
    query: str,
) -> Optional[str]:

    match = re.search(
        r"\bGEM/\d{4}/B/\d{5,}\b",
        query,
        re.IGNORECASE,
    )

    if match:
        return match.group(0).upper()

    return None


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"chunks.json not found:\n{CHUNKS_FILE}"
        )

    if not MAPPING_FILE.exists():
        raise FileNotFoundError(
            f"chunk_mapping.json not found:\n{MAPPING_FILE}"
        )

    if not FAISS_FILE.exists():
        raise FileNotFoundError(
            f"faiss.index not found:\n{FAISS_FILE}"
        )

    with CHUNKS_FILE.open(
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if isinstance(data, list):
        chunks = data
    else:
        chunks = data.get(
            "chunks",
            []
        )

    with MAPPING_FILE.open(
        "r",
        encoding="utf-8",
    ) as f:

        mapping = json.load(f)

    index = faiss.read_index(
        str(FAISS_FILE)
    )

    if not (
        index.ntotal
        == len(chunks)
        == len(mapping)
    ):

        raise ValueError(
            "FAISS/chunks/mapping mismatch:\n"
            f"FAISS vectors = {index.ntotal}\n"
            f"Chunks = {len(chunks)}\n"
            f"Mapping = {len(mapping)}"
        )

    # Verify vector order
    for i, (
        chunk,
        item,
    ) in enumerate(
        zip(chunks, mapping)
    ):

        if item.get(
            "vector_index"
        ) != i:

            raise ValueError(
                f"Invalid vector_index at position {i}"
            )

        if item.get(
            "chunk_id"
        ) != chunk.get(
            "chunk_id"
        ):

            raise ValueError(
                f"Chunk/mapping mismatch at "
                f"vector {i}"
            )

    return (
        chunks,
        mapping,
        index,
    )


# ============================================================
# EMBEDDING MODEL
# ============================================================

_EMBEDDING_MODEL = None


def get_embedding_model():

    global _EMBEDDING_MODEL

    if _EMBEDDING_MODEL is None:

        _EMBEDDING_MODEL = SentenceTransformer(
            MODEL_NAME
        )

    return _EMBEDDING_MODEL


# ============================================================
# CHUNK HELPERS
# ============================================================

def get_structured_fields(
    chunk: Dict[str, Any],
) -> List[Dict[str, Any]]:

    fields = chunk.get(
        "structured_fields",
        [],
    )

    if isinstance(
        fields,
        list,
    ):
        return fields

    return []


def get_source(
    chunk: Dict[str, Any],
) -> Dict[str, Any]:

    source = chunk.get(
        "source"
    )

    if isinstance(
        source,
        dict,
    ):
        return source

    return {}


def get_document_name(
    chunk: Dict[str, Any],
) -> str:

    source = get_source(
        chunk
    )

    value = source.get(
        "document"
    )

    if value:
        return str(value)

    for key in [
        "document_name",
        "file_name",
    ]:

        value = chunk.get(
            key
        )

        if value:
            return str(value)

    return "Unknown"


def get_section(
    chunk: Dict[str, Any],
) -> Optional[str]:

    source = get_source(
        chunk
    )

    value = (
        source.get("section")
        or chunk.get("section_title")
    )

    if value:
        return str(value)

    return None


def get_subsection(
    chunk: Dict[str, Any],
) -> Optional[str]:

    source = get_source(
        chunk
    )

    value = (
        source.get("subsection")
        or chunk.get("subsection_title")
    )

    if value:
        return str(value)

    return None


def get_page_range(
    chunk: Dict[str, Any],
) -> Tuple[
    Optional[int],
    Optional[int],
]:

    source = get_source(
        chunk
    )

    start = source.get(
        "page_start"
    )

    end = source.get(
        "page_end"
    )

    if start is None:
        start = chunk.get(
            "page_start"
        )

    if end is None:
        end = chunk.get(
            "page_end"
        )

    return (
        start,
        end,
    )


def get_chunk_text(
    chunk: Dict[str, Any],
) -> str:

    return str(
        chunk.get(
            "text",
            "",
        )
    )


def get_searchable_text(
    chunk: Dict[str, Any],
) -> str:

    parts = []

    parts.append(
        get_chunk_text(
            chunk
        )
    )

    embedding_text = chunk.get(
        "embedding_text",
        "",
    )

    if embedding_text:
        parts.append(
            str(
                embedding_text
            )
        )

    for item in get_structured_fields(
        chunk
    ):

        if not isinstance(
            item,
            dict,
        ):
            continue

        parts.append(
            str(
                item.get(
                    "field",
                    "",
                )
            )
        )

        parts.append(
            str(
                item.get(
                    "value",
                    "",
                )
            )
        )

    return " ".join(parts)


# ============================================================
# BID FILTER
# ============================================================

def filter_by_bid(
    chunks: List[Dict[str, Any]],
    bid_number: str,
) -> List[int]:

    bid_number = bid_number.upper().strip()

    results = []

    for i, chunk in enumerate(
        chunks
    ):

        chunk_bid = str(
            chunk.get(
                "bid_number",
                "",
            )
        ).upper().strip()

        if chunk_bid == bid_number:
            results.append(i)

    return results


# ============================================================
# STRUCTURED FIELD MATCHING
# ============================================================

def field_match_score(
    chunk: Dict[str, Any],
    query_type: str,
) -> Tuple[
    float,
    Optional[str],
    Optional[str],
]:

    aliases = FIELD_ALIASES.get(
        query_type,
        [],
    )

    best_score = 0.0
    best_field = None
    best_value = None

    for item in get_structured_fields(
        chunk
    ):

        if not isinstance(
            item,
            dict,
        ):
            continue

        field_original = str(
            item.get(
                "field",
                "",
            )
        )

        value = str(
            item.get(
                "value",
                "",
            )
        ).strip()

        field = normalize(
            field_original
        )

        if not field:
            continue

        for alias in aliases:

            alias_norm = normalize(
                alias
            )

            if not alias_norm:
                continue

            if field == alias_norm:

                score = (
                    2.0
                    if value
                    else 1.0
                )

            elif alias_norm in field:

                score = (
                    1.8
                    if value
                    else 0.9
                )

            elif field in alias_norm:

                score = (
                    1.6
                    if value
                    else 0.8
                )

            else:
                continue

            if score > best_score:

                best_score = score
                best_field = field_original
                best_value = value

    return (
        best_score,
        best_field,
        best_value,
    )


# ============================================================
# BROAD EVIDENCE SCORING
# ============================================================

def broad_evidence_score(
    chunk: Dict[str, Any],
    query_type: Optional[str],
) -> Tuple[
    float,
    List[str],
    List[str],
]:

    if query_type not in BROAD_QUERY_TYPES:
        return (
            0.0,
            [],
            [],
        )

    text = normalize(
        get_searchable_text(
            chunk
        )
    )

    if not text:
        return (
            0.0,
            [],
            [],
        )

    families = BROAD_EVIDENCE.get(
        query_type,
        {},
    )

    family_hits = []
    matched_phrases = []

    for family, phrases in families.items():

        hits = []

        for phrase in phrases:

            phrase_norm = normalize(
                phrase
            )

            if (
                phrase_norm
                and phrase_norm in text
            ):

                hits.append(
                    phrase
                )

        if hits:

            family_hits.append(
                family
            )

            matched_phrases.extend(
                hits
            )

    if not family_hits:
        return (
            0.0,
            [],
            [],
        )

    score = min(
        4.0,
        1.25 * len(
            family_hits
        ),
    )

    score += min(
        2.0,
        0.20 * len(
            matched_phrases
        ),
    )

    # Generic "Document required from seller"
    # should NOT dominate eligibility.
    if query_type == "eligibility":

        if "document required from seller" in text:
            score -= 4.0

        requirement_phrases = [
            "minimum",
            "shall",
            "must",
            "required",
            "criteria",
            "same or similar",
            "orders of at least",
            "not under liquidation",
            "not bankrupt",
            "net worth",
            "financial standing",
        ]

        requirement_hits = sum(
            1
            for phrase in requirement_phrases
            if phrase in text
        )

        score += min(
            3.0,
            0.40 * requirement_hits,
        )

    return (
        max(
            0.0,
            score,
        ),
        family_hits,
        matched_phrases,
    )


# ============================================================
# SECTION RELEVANCE
# ============================================================

def section_relevance(
    chunk: Dict[str, Any],
    query_type: Optional[str],
) -> float:

    section = normalize(
        get_section(chunk)
        or ""
    )

    subsection = normalize(
        get_subsection(chunk)
        or ""
    )

    text = normalize(
        get_searchable_text(
            chunk
        )
    )

    score = 0.0

    if query_type == "eligibility":

        for phrase in [
            "eligibility",
            "experience",
            "turnover",
            "qualification",
            "financial",
            "technical",
            "certification",
        ]:

            if phrase in section:
                score += 0.35

            if phrase in subsection:
                score += 0.20

        for phrase in [
            "minimum",
            "same or similar",
            "orders of at least",
            "not under liquidation",
            "not bankrupt",
            "net worth",
        ]:

            if phrase in text:
                score += 0.25

    elif query_type == "documents_required":

        if "document required" in text:
            score += 2.0

        if "seller" in text:
            score += 0.5

    elif query_type == "technical_requirements":

        if "technical" in section:
            score += 1.0

        if "technical" in subsection:
            score += 0.5

    elif query_type == "financial_requirements":

        if "financial" in section:
            score += 1.0

        if "financial" in subsection:
            score += 0.5

        if "turnover" in text:
            score += 0.5

    return score


# ============================================================
# SEMANTIC SEARCH
# ============================================================

def semantic_search(
    query: str,
    chunks: List[Dict[str, Any]],
    candidate_indices: List[int],
    index,
    query_type: Optional[str] = None,
) -> List[Dict[str, Any]]:

    if not candidate_indices:
        return []

    model = get_embedding_model()

    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(
        "float32"
    )

    search_k = min(
        index.ntotal,
        max(
            FAISS_TOP_K,
            len(candidate_indices),
        ),
    )

    scores, indices = index.search(
        query_vector,
        search_k,
    )

    allowed = set(
        candidate_indices
    )

    results = []

    for score, vector_index in zip(
        scores[0],
        indices[0],
    ):

        vector_index = int(
            vector_index
        )

        if vector_index < 0:
            continue

        if vector_index not in allowed:
            continue

        results.append(
            {
                "index": vector_index,
                "semantic_score": float(score),
                "lexical_score": 0.0,
                "structured_score": 0.0,
                "metadata_score": 0.0,
                "query_type_evidence": 0.0,
                "field": None,
                "value": None,
                "chunk": chunks[
                    vector_index
                ],
                "match_type": "semantic",
            }
        )

        if len(results) >= FAISS_TOP_K:
            break

    return results


# ============================================================
# FULL BID EVIDENCE SEARCH
# ============================================================

def full_bid_evidence_search(
    query: str,
    chunks: List[Dict[str, Any]],
    candidate_indices: List[int],
    query_type: Optional[str],
) -> List[Dict[str, Any]]:
    """
    IMPORTANT FIX:

    For broad questions, do not rely only on FAISS.

    Search EVERY chunk belonging to the selected bid.

    This allows us to find:
        - turnover
        - experience
        - certifications
        - compliance
        - technical requirements
        - financial requirements

    even when FAISS ranks another chunk higher.
    """

    if query_type not in BROAD_QUERY_TYPES:
        return []

    query_norm = normalize(
        query
    )

    stopwords = {
        "what",
        "are",
        "the",
        "is",
        "for",
        "of",
        "a",
        "an",
        "in",
        "on",
        "to",
        "from",
        "and",
        "or",
        "does",
        "do",
        "can",
        "please",
        "tell",
        "me",
        "about",
        "criteria",
        "requirements",
        "required",
    }

    query_terms = {
        term
        for term in query_norm.split()
        if len(term) >= 3
        and term not in stopwords
        and not term.startswith("gem")
    }

    results = []

    for idx in candidate_indices:

        chunk = chunks[
            idx
        ]

        text = normalize(
            get_searchable_text(
                chunk
            )
        )

        if not text:
            continue

        (
            evidence_score,
            families,
            phrases,
        ) = broad_evidence_score(
            chunk,
            query_type,
        )

        if query_terms:

            term_hits = sum(
                1
                for term in query_terms
                if term in text
            )

            lexical_score = (
                term_hits
                / len(query_terms)
            )

        else:

            lexical_score = 0.0

        section_score = section_relevance(
            chunk,
            query_type,
        )

        if (
            evidence_score <= 0
            and lexical_score <= 0
            and section_score <= 0
        ):
            continue

        final_score = (
            evidence_score * 2.0
            + lexical_score * 0.5
            + section_score
        )

        if (
            query_type == "eligibility"
            and "document required from seller" in text
        ):

            final_score -= 5.0

        results.append(
            {
                "index": idx,
                "semantic_score": 0.0,
                "lexical_score": lexical_score,
                "structured_score": 0.0,
                "metadata_score": evidence_score,
                "query_type_evidence": 0.0,
                "field": None,
                "value": None,
                "chunk": chunk,
                "match_type": "evidence_scan",
                "evidence_families": families,
                "evidence_matches": phrases,
                "section_score": section_score,
                "final_score": final_score,
            }
        )

    results.sort(
        key=lambda x: x[
            "final_score"
        ],
        reverse=True,
    )

    return results


# ============================================================
# MERGE RESULTS
# ============================================================

def merge_results(
    semantic_results: List[Dict[str, Any]],
    evidence_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    merged = {}

    for result in (
        semantic_results
        + evidence_results
    ):

        chunk = result[
            "chunk"
        ]

        key = (
            chunk.get(
                "chunk_id"
            )
            or result[
                "index"
            ]
        )

        if key not in merged:

            merged[key] = dict(
                result
            )

            continue

        existing = merged[
            key
        ]

        existing[
            "semantic_score"
        ] = max(
            float(
                existing.get(
                    "semantic_score",
                    0.0,
                )
                or 0.0
            ),
            float(
                result.get(
                    "semantic_score",
                    0.0,
                )
                or 0.0
            ),
        )

        existing[
            "lexical_score"
        ] = max(
            float(
                existing.get(
                    "lexical_score",
                    0.0,
                )
                or 0.0
            ),
            float(
                result.get(
                    "lexical_score",
                    0.0,
                )
                or 0.0
            ),
        )

        existing[
            "metadata_score"
        ] = max(
            float(
                existing.get(
                    "metadata_score",
                    0.0,
                )
                or 0.0
            ),
            float(
                result.get(
                    "metadata_score",
                    0.0,
                )
                or 0.0
            ),
        )

        existing[
            "section_score"
        ] = max(
            float(
                existing.get(
                    "section_score",
                    0.0,
                )
                or 0.0
            ),
            float(
                result.get(
                    "section_score",
                    0.0,
                )
                or 0.0
            ),
        )

        existing[
            "evidence_families"
        ] = list(
            dict.fromkeys(
                list(
                    existing.get(
                        "evidence_families",
                        [],
                    )
                )
                + list(
                    result.get(
                        "evidence_families",
                        [],
                    )
                )
            )
        )

        existing[
            "evidence_matches"
        ] = list(
            dict.fromkeys(
                list(
                    existing.get(
                        "evidence_matches",
                        [],
                    )
                )
                + list(
                    result.get(
                        "evidence_matches",
                        [],
                    )
                )
            )
        )

        if result.get(
            "match_type"
        ) == "evidence_scan":

            existing[
                "match_type"
            ] = "hybrid"

    return list(
        merged.values()
    )


# ============================================================
# HYBRID RANKING
# ============================================================

def hybrid_rank(
    results: List[Dict[str, Any]],
    query_type: Optional[str],
) -> List[Dict[str, Any]]:

    ranked = []

    for result in results:

        chunk = result[
            "chunk"
        ]

        semantic = float(
            result.get(
                "semantic_score",
                0.0,
            )
            or 0.0
        )

        lexical = float(
            result.get(
                "lexical_score",
                0.0,
            )
            or 0.0
        )

        metadata = float(
            result.get(
                "metadata_score",
                0.0,
            )
            or 0.0
        )

        section_score = float(
            result.get(
                "section_score",
                0.0,
            )
            or 0.0
        )

        (
            evidence_score,
            families,
            phrases,
        ) = broad_evidence_score(
            chunk,
            query_type,
        )

        all_families = list(
            dict.fromkeys(
                list(
                    result.get(
                        "evidence_families",
                        [],
                    )
                )
                + families
            )
        )

        all_phrases = list(
            dict.fromkeys(
                list(
                    result.get(
                        "evidence_matches",
                        [],
                    )
                )
                + phrases
            )
        )

        if query_type in BROAD_QUERY_TYPES:

            final_score = (
                semantic
                + lexical * 0.75
                + max(
                    metadata,
                    evidence_score,
                ) * 2.0
                + section_score
            )

            if query_type == "eligibility":

                text = normalize(
                    get_searchable_text(
                        chunk
                    )
                )

                # Strongly demote generic seller checklist.
                if "document required from seller" in text:
                    final_score -= 5.0

                requirement_phrases = [
                    "minimum",
                    "shall",
                    "must",
                    "same or similar",
                    "orders of at least",
                    "not under liquidation",
                    "not bankrupt",
                    "net worth",
                    "financial standing",
                ]

                requirement_hits = sum(
                    1
                    for phrase in requirement_phrases
                    if phrase in text
                )

                final_score += min(
                    3.0,
                    requirement_hits * 0.4,
                )

        else:

            final_score = (
                semantic
                + 1.5
                * float(
                    result.get(
                        "query_type_evidence",
                        0.0,
                    )
                    or 0.0
                )
            )

        updated = dict(
            result
        )

        updated[
            "metadata_score"
        ] = max(
            metadata,
            evidence_score,
        )

        updated[
            "evidence_families"
        ] = all_families

        updated[
            "evidence_matches"
        ] = all_phrases

        updated[
            "final_score"
        ] = final_score

        updated[
            "score"
        ] = final_score

        ranked.append(
            updated
        )

    ranked.sort(
        key=lambda x: (
            x.get(
                "final_score",
                0.0,
            ),
            len(
                x.get(
                    "evidence_families",
                    [],
                )
            ),
            x.get(
                "semantic_score",
                0.0,
            )
            or 0.0,
        ),
        reverse=True,
    )

    return ranked


# ============================================================
# DIVERSE BROAD RESULT SELECTION
# ============================================================

def select_diverse_broad_results(
    ranked: List[Dict[str, Any]],
    query_type: Optional[str],
    limit: int,
) -> List[Dict[str, Any]]:

    if query_type not in BROAD_QUERY_TYPES:
        return ranked[
            :limit
        ]

    selected = []
    selected_ids = set()
    selected_families = set()

    # --------------------------------------------------------
    # First pass:
    # Prefer chunks that add a new evidence family.
    # --------------------------------------------------------

    for result in ranked:

        chunk = result[
            "chunk"
        ]

        key = (
            chunk.get(
                "chunk_id"
            )
            or result[
                "index"
            ]
        )

        if key in selected_ids:
            continue

        families = set(
            result.get(
                "evidence_families",
                [],
            )
        )

        new_families = (
            families
            - selected_families
        )

        if new_families:

            selected.append(
                result
            )

            selected_ids.add(
                key
            )

            selected_families.update(
                families
            )

        if len(
            selected
        ) >= limit:

            break

    # --------------------------------------------------------
    # Second pass:
    # Fill remaining slots by score.
    # --------------------------------------------------------

    for result in ranked:

        chunk = result[
            "chunk"
        ]

        key = (
            chunk.get(
                "chunk_id"
            )
            or result[
                "index"
            ]
        )

        if key in selected_ids:
            continue

        selected.append(
            result
        )

        selected_ids.add(
            key
        )

        if len(
            selected
        ) >= limit:

            break

    return selected[
        :limit
    ]


# ============================================================
# STRUCTURED SEARCH
# ============================================================

def structured_search(
    chunks: List[Dict[str, Any]],
    candidate_indices: List[int],
    query_type: Optional[str],
) -> List[Dict[str, Any]]:

    if query_type not in STRUCTURED_QUERY_TYPES:
        return []

    results = []

    for index in candidate_indices:

        chunk = chunks[
            index
        ]

        (
            score,
            field,
            value,
        ) = field_match_score(
            chunk,
            query_type,
        )

        if score <= 0:
            continue

        results.append(
            {
                "index": index,
                "semantic_score": None,
                "lexical_score": 0.0,
                "structured_score": score,
                "metadata_score": 0.0,
                "query_type_evidence": 1.0,
                "field": field,
                "value": value,
                "chunk": chunk,
                "match_type": "structured",
                "final_score": 100.0 + score,
                "score": 100.0 + score,
            }
        )

    results.sort(
        key=lambda x: (
            x[
                "structured_score"
            ],
            x[
                "index"
            ],
        ),
        reverse=True,
    )

    return results


# ============================================================
# MAIN RETRIEVE FUNCTION
# ============================================================

def retrieve(
    query: str,
    current_bid_number: Optional[str] = None,
) -> Dict[str, Any]:

    chunks, mapping, index = load_data()

    query_type = detect_query_type(
        query
    )

    detected_bid_number = detect_bid_number(
        query
    )

    bid_number = (
        detected_bid_number
        or (
            current_bid_number.upper()
            if current_bid_number
            else None
        )
    )

    # ========================================================
    # NO BID NUMBER
    # ========================================================

    if not bid_number:

        return {
            "query": query,
            "query_type": query_type,
            "bid_number": None,
            "candidate_count": 0,
            "requires_bid_number": True,
            "message": (
                "Please provide the bid number "
                "(for example, GEM/2026/B/7442665) "
                "so I can identify the correct tender."
            ),
            "results": [],
        }

    bid_number = bid_number.upper()

    # ========================================================
    # FILTER TO CORRECT TENDER
    # ========================================================

    candidate_indices = filter_by_bid(
        chunks,
        bid_number,
    )

    if not candidate_indices:

        return {
            "query": query,
            "query_type": query_type,
            "bid_number": bid_number,
            "candidate_count": 0,
            "requires_bid_number": False,
            "message": (
                f"No tender data was found for "
                f"{bid_number}."
            ),
            "results": [],
        }

    # ========================================================
    # EXACT / STRUCTURED SEARCH
    # ========================================================

    structured_results = structured_search(
        chunks,
        candidate_indices,
        query_type,
    )

    if structured_results:

        return {
            "query": query,
            "query_type": query_type,
            "bid_number": bid_number,
            "candidate_count": len(
                candidate_indices
            ),
            "requires_bid_number": False,
            "message": None,
            "results": structured_results[
                :TOP_K
            ],
        }

    # ========================================================
    # FAISS SEARCH
    # ========================================================

    semantic_results = semantic_search(
        query,
        chunks,
        candidate_indices,
        index,
        query_type,
    )

    # ========================================================
    # FULL BID EVIDENCE SEARCH
    #
    # THIS IS THE IMPORTANT FIX.
    # ========================================================

    evidence_results = full_bid_evidence_search(
        query,
        chunks,
        candidate_indices,
        query_type,
    )

    # ========================================================
    # MERGE
    # ========================================================

    merged = merge_results(
        semantic_results,
        evidence_results,
    )

    # ========================================================
    # HYBRID RANK
    # ========================================================

    ranked = hybrid_rank(
        merged,
        query_type,
    )

    # ========================================================
    # BROAD QUESTION
    # ========================================================

    if query_type in BROAD_QUERY_TYPES:

        final_results = select_diverse_broad_results(
            ranked,
            query_type,
            BROAD_TOP_K,
        )

    else:

        final_results = ranked[
            :TOP_K
        ]

    return {
        "query": query,
        "query_type": query_type,
        "bid_number": bid_number,
        "candidate_count": len(
            candidate_indices
        ),
        "requires_bid_number": False,
        "message": None,
        "results": final_results,
    }


# ============================================================
# PRINT RESULT
# ============================================================

def print_result(
    rank: int,
    result: Dict[str, Any],
) -> None:

    chunk = result[
        "chunk"
    ]

    print(
        "-" * 80
    )

    print(
        "Rank:",
        rank,
    )

    print(
        "Final Score:",
        round(
            float(
                result.get(
                    "final_score",
                    result.get(
                        "score",
                        0.0,
                    ),
                )
                or 0.0
            ),
            4,
        ),
    )

    semantic_score = result.get(
        "semantic_score"
    )

    if semantic_score is not None:

        print(
            "Semantic Score:",
            round(
                float(
                    semantic_score
                ),
                4,
            ),
        )

    print(
        "Lexical Score:",
        round(
            float(
                result.get(
                    "lexical_score",
                    0.0,
                )
                or 0.0
            ),
            4,
        ),
    )

    print(
        "Structured Score:",
        round(
            float(
                result.get(
                    "structured_score",
                    0.0,
                )
                or 0.0
            ),
            4,
        ),
    )

    print(
        "Evidence/Metadata Score:",
        round(
            float(
                result.get(
                    "metadata_score",
                    0.0,
                )
                or 0.0
            ),
            4,
        ),
    )

    print(
        "Section Score:",
        round(
            float(
                result.get(
                    "section_score",
                    0.0,
                )
                or 0.0
            ),
            4,
        ),
    )

    families = result.get(
        "evidence_families",
        [],
    )

    if families:

        print(
            "Evidence Families:",
            ", ".join(
                families
            ),
        )

    matches = result.get(
        "evidence_matches",
        [],
    )

    if matches:

        print(
            "Evidence Matches:",
            ", ".join(
                matches[:12]
            ),
        )

    print(
        "Query-Type Evidence:",
        round(
            float(
                result.get(
                    "query_type_evidence",
                    0.0,
                )
                or 0.0
            ),
            4,
        ),
    )

    print(
        "Match Type:",
        result.get(
            "match_type"
        ),
    )

    print(
        "Tender:",
        chunk.get(
            "tender_id"
        ),
    )

    print(
        "Bid:",
        chunk.get(
            "bid_number"
        ),
    )

    print(
        "Document:",
        get_document_name(
            chunk
        ),
    )

    print(
        "Section:",
        get_section(
            chunk
        ),
    )

    subsection = get_subsection(
        chunk
    )

    if subsection:

        print(
            "Subsection:",
            subsection,
        )

    start, end = get_page_range(
        chunk
    )

    if (
        start is not None
        and end is not None
    ):

        print(
            "Pages:",
            start,
            "-",
            end,
        )

    elif start is not None:

        print(
            "Page:",
            start,
        )

    else:

        print(
            "Pages: Unknown"
        )

    if result.get(
        "field"
    ):

        print(
            "Field:",
            result[
                "field"
            ],
        )

    if result.get(
        "value"
    ):

        print(
            "Answer:",
            result[
                "value"
            ],
        )

    print(
        "Chunk:",
        chunk.get(
            "chunk_id"
        ),
    )

    print(
        "Text:"
    )

    print(
        get_chunk_text(
            chunk
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "TENDER HYBRID RETRIEVER"
    )

    print(
        "=" * 80
    )

    query = input(
        "Question: "
    ).strip()

    if not query:
        return

    query_type = detect_query_type(
        query
    )

    detected_bid_number = detect_bid_number(
        query
    )

    print()

    print(
        "Query type:",
        query_type,
    )

    print(
        "Bid number:",
        detected_bid_number
        or "Not specified",
    )

    print()

    result = retrieve(
        query
    )

    if result.get(
        "requires_bid_number",
        False,
    ):

        print(
            "Candidates:",
            0,
        )

        print()

        print(
            "CLARIFICATION REQUIRED"
        )

        print(
            result[
                "message"
            ]
        )

        return

    if not result.get(
        "results"
    ):

        print(
            "Candidates:",
            result.get(
                "candidate_count",
                0,
            ),
        )

        print()

        print(
            result.get(
                "message",
                "No relevant evidence found.",
            )
        )

        return

    print(
        "Candidates:",
        result[
            "candidate_count"
        ],
    )

    print()

    for rank, item in enumerate(
        result[
            "results"
        ],
        start=1,
    ):

        print_result(
            rank,
            item
        )


if __name__ == "__main__":
    main()