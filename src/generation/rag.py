from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import ollama


# ============================================================
# PROJECT PATH
# ============================================================

SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retrieval.retriever import retrieve


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "qwen3:4b"

MAX_CONTEXT_CHARS = 14000
MAX_GENERATION_TOKENS = 500

NOT_AVAILABLE = (
    "The information is not available in the retrieved tender documents."
)


# ============================================================
# HELPERS
# ============================================================

def normalize(text: Any) -> str:
    if text is None:
        return ""

    return re.sub(r"\s+", " ", str(text).strip().lower())


def clean_answer(text: str) -> str:
    if not text:
        return ""

    text = str(text).strip()

    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    text = re.sub(
        r"^\s*answer\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    return text.strip()


# ============================================================
# BID NUMBER
# ============================================================

BID_PATTERN = re.compile(
    r"\bGEM/\d{4}/B/\d+\b",
    re.IGNORECASE,
)


def detect_bid_number(question: str) -> Optional[str]:
    match = BID_PATTERN.search(question)

    if not match:
        return None

    return match.group(0).upper()


# ============================================================
# QUESTION TYPE
# ============================================================

def detect_question_type(question: str) -> str:
    q = normalize(question)

    # --------------------------------------------------------
    # EMD EXEMPTION
    # --------------------------------------------------------

    if (
        "emd exemption" in q
        or "exemption from emd" in q
        or "emd exempt" in q
        or ("emd" in q and "exemption" in q)
    ):
        return "emd_exemption"

    # --------------------------------------------------------
    # EMD AMOUNT
    # --------------------------------------------------------

    if (
        "emd amount" in q
        or ("emd" in q and "amount" in q)
    ):
        return "emd_amount"

    # --------------------------------------------------------
    # BID OPENING
    # --------------------------------------------------------

    if (
        "bid opening" in q
        or "opening date" in q
        or "opening time" in q
    ):
        return "bid_opening"

    # --------------------------------------------------------
    # BID END
    # --------------------------------------------------------

    if (
        "bid end" in q
        or "end date" in q
        or "closing date" in q
        or "closing time" in q
    ):
        return "bid_end"

    # --------------------------------------------------------
    # BID VALIDITY
    # --------------------------------------------------------

    if (
        "bid validity" in q
        or "offer validity" in q
        or "validity of bid" in q
    ):
        return "bid_validity"

    # --------------------------------------------------------
    # TOTAL QUANTITY
    # --------------------------------------------------------

    if "total quantity" in q:
        return "total_quantity"

    # --------------------------------------------------------
    # TYPE OF BID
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
        or "auto extension counts" in q
        or "number of auto extension" in q
        or "number of auto-extension" in q
    ):
        return "auto_extension_count"

    # --------------------------------------------------------
    # AUTO EXTENSION DAYS
    # --------------------------------------------------------

    if (
        "auto extended" in q
        or "auto-extension" in q
        or "automatically extended" in q
        or "automatic bid extension" in q
        or (
            "number of days" in q
            and "extension" in q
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
        or "time allowed for technical" in q
    ):
        return "technical_clarification"

    # --------------------------------------------------------
    # PURCHASE PREFERENCE
    # --------------------------------------------------------

    if (
        "purchase preference" in q
        or "mii purchase preference" in q
        or "make in india" in q
        or (
            "mii" in q
            and "preference" in q
        )
    ):
        return "purchase_preference"

    # --------------------------------------------------------
    # ALLOWED SUPPLIERS
    # --------------------------------------------------------

    if (
        "which suppliers" in q
        or "suppliers are allowed" in q
        or "allowed to participate" in q
        or "who can participate" in q
        or "which sellers" in q
        or "eligible suppliers" in q
        or "local suppliers" in q
        or "class 1" in q
        or "class 2" in q
    ):
        return "allowed_suppliers"

    # --------------------------------------------------------
    # SELLER DOCUMENTS
    # --------------------------------------------------------

    if (
        "documents required from the seller" in q
        or "documents required from seller" in q
        or "required documents" in q
        or "documents are required" in q
        or "what documents" in q
    ):
        return "documents_required"

    # --------------------------------------------------------
    # EXPERIENCE
    # --------------------------------------------------------

    if (
        "past project experience" in q
        or "project experience" in q
        or "past experience" in q
        or "experience criteria" in q
        or "experience requirement" in q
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

    if (
        "warranty" in q
        or "warranty requirement" in q
    ):
        return "warranty"

    # --------------------------------------------------------
    # CERTIFICATES
    # --------------------------------------------------------

    if (
        "certificates" in q
        or "certificate required" in q
        or "certification requirements" in q
    ):
        return "certificates"

    return "general"


# ============================================================
# RESULT HELPERS
# ============================================================

def get_chunk(result: Dict[str, Any]) -> Dict[str, Any]:
    chunk = result.get("chunk")

    if isinstance(chunk, dict):
        return chunk

    return {}


def get_field(result: Dict[str, Any]) -> str:
    return str(
        result.get("field")
        or get_chunk(result).get("field")
        or ""
    ).strip()


def get_value(result: Dict[str, Any]) -> str:
    value = (
        result.get("value")
        if result.get("value") is not None
        else get_chunk(result).get("value")
    )

    if value is None:
        return ""

    return str(value).strip()


def get_text(result: Dict[str, Any]) -> str:
    chunk = get_chunk(result)

    text = (
        chunk.get("text")
        or result.get("text")
        or chunk.get("embedding_text")
        or ""
    )

    return str(text).strip()


def get_chunk_id(result: Dict[str, Any]) -> str:
    chunk = get_chunk(result)

    return str(
        chunk.get("chunk_id")
        or result.get("chunk_id")
        or ""
    ).strip()


def combined_text(result: Dict[str, Any]) -> str:
    return normalize(
        get_field(result)
        + " "
        + get_value(result)
        + " "
        + get_text(result)
    )


# ============================================================
# DIRECT FIELD SEARCH
# ============================================================

def find_direct_field(
    results: List[Dict[str, Any]],
    terms: List[str],
) -> Optional[Dict[str, Any]]:

    for result in results:

        field = normalize(get_field(result))
        value = get_value(result)

        if not field or not value:
            continue

        if all(
            normalize(term) in field
            for term in terms
        ):
            return result

    return None


def direct_answer(result: Dict[str, Any]) -> Optional[str]:

    value = get_value(result)

    if value:
        return value

    direct = result.get("_direct_answer")

    if direct:
        return str(direct).strip()

    return None


# ============================================================
# EXACT STRUCTURED ANSWERS
# ============================================================

def answer_exact_structured(
    results: List[Dict[str, Any]],
    question_type: str,
) -> Optional[Dict[str, Any]]:

    if not results:
        return None

    # --------------------------------------------------------
    # EMD AMOUNT
    # --------------------------------------------------------

    if question_type == "emd_amount":

        result = find_direct_field(
            results,
            ["emd amount"],
        )

        if result:
            return result

        for result in results:

            if (
                "emd amount" in combined_text(result)
                and get_value(result)
            ):
                return result

    # --------------------------------------------------------
    # BID OPENING
    # --------------------------------------------------------

    elif question_type == "bid_opening":

        result = find_direct_field(
            results,
            ["bid opening date/time"],
        )

        if result:
            return result

        for result in results:

            if (
                "bid opening date/time" in combined_text(result)
                and get_value(result)
            ):
                return result

    # --------------------------------------------------------
    # BID END
    # --------------------------------------------------------

    elif question_type == "bid_end":

        result = find_direct_field(
            results,
            ["bid end date/time"],
        )

        if result:
            return result

        for result in results:

            if (
                "bid end date/time" in combined_text(result)
                and get_value(result)
            ):
                return result

    # --------------------------------------------------------
    # BID VALIDITY
    # --------------------------------------------------------

    elif question_type == "bid_validity":

        result = find_direct_field(
            results,
            ["bid offer validity"],
        )

        if result:
            return result

        for result in results:

            if (
                "bid offer validity" in combined_text(result)
                and get_value(result)
            ):
                return result

    # --------------------------------------------------------
    # TOTAL QUANTITY
    # --------------------------------------------------------

    elif question_type == "total_quantity":

        result = find_direct_field(
            results,
            ["total quantity"],
        )

        if result:
            return result

    # --------------------------------------------------------
    # BID TYPE
    # --------------------------------------------------------

    elif question_type == "bid_type":

        result = find_direct_field(
            results,
            ["type of bid"],
        )

        if result:
            return result

        for result in results:

            text = combined_text(result)

            if "two packet bid" in text:

                return {
                    **result,
                    "_direct_answer": "Two Packet Bid",
                }

    # --------------------------------------------------------
    # AUTO EXTENSION COUNT
    # --------------------------------------------------------

    elif question_type == "auto_extension_count":

        for result in results:

            field = normalize(get_field(result))
            value = get_value(result)

            if not value:
                continue

            if (
                "auto extension count" in field
                or "number of auto extension count" in field
            ):
                return result

        for result in results:

            text = get_text(result)

            match = re.search(
                r"Number of Auto Extension count\s*\|\s*(\d+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:

                return {
                    **result,
                    "_direct_answer": match.group(1),
                }

    # --------------------------------------------------------
    # AUTO EXTENSION DAYS
    # --------------------------------------------------------

    elif question_type == "auto_extension_days":

        for result in results:

            field = normalize(get_field(result))
            value = get_value(result)

            if not value:
                continue

            if (
                "number of days for which bid would be auto" in field
                or "auto extended" in field
            ):
                return result

        for result in results:

            text = get_text(result)

            match = re.search(
                r"Number of days for which Bid would be auto\s*-\s*extended\s*\|\s*([^\n]+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:

                return {
                    **result,
                    "_direct_answer": match.group(1).strip(),
                }

    # --------------------------------------------------------
    # TECHNICAL CLARIFICATION
    # --------------------------------------------------------

    elif question_type == "technical_clarification":

        for result in results:

            field = normalize(get_field(result))
            value = get_value(result)

            if (
                value
                and "time allowed for technical clarifications"
                in field
            ):
                return result

        for result in results:

            text = get_text(result)

            match = re.search(
                r"Time allowed for Technical Clarifications during technical evaluation\s*\|\s*([^\n]+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:

                return {
                    **result,
                    "_direct_answer": match.group(1).strip(),
                }

    return None


# ============================================================
# CONTEXT BUILDER
# ============================================================

def build_context(
    results: List[Dict[str, Any]],
) -> str:

    if not results:
        return ""

    blocks = []
    seen = set()

    for result in results:

        chunk_id = get_chunk_id(result)

        if chunk_id and chunk_id in seen:
            continue

        if chunk_id:
            seen.add(chunk_id)

        parts = []

        field = get_field(result)
        value = get_value(result)
        text = get_text(result)

        if field:
            parts.append(
                f"FIELD: {field}"
            )

        if value:
            parts.append(
                f"VALUE: {value}"
            )

        if text:
            parts.append(
                f"TEXT: {text}"
            )

        if parts:
            blocks.append(
                "\n".join(parts)
            )

    return "\n\n---\n\n".join(
        blocks
    )[:MAX_CONTEXT_CHARS]


# ============================================================
# RELEVANT RESULT COLLECTION
# ============================================================

def collect_relevant_results(
    results: List[Dict[str, Any]],
    question_type: str,
) -> List[Dict[str, Any]]:

    if not results:
        return []

    keyword_map = {

        "past_experience": [
            "experience criteria",
            "past experience",
            "project experience",
            "financial years",
            "contract",
            "satisfactory performance",
            "order",
        ],

        "turnover": [
            "turnover",
            "annual financial turnover",
            "average annual turnover",
        ],

        "documents_required": [
            "document required from seller",
            "experience criteria",
            "bidder turnover",
            "additional doc",
            "supporting document",
        ],

        "warranty": [
            "warranty",
            "comprehensive warranty",
            "standard warranty",
        ],

        "certificates": [
            "bis licence",
            "type test",
            "approval certificate",
            "iso 9001",
            "certificate",
        ],

        "emd_exemption": [
            "emd exemption",
            "mse",
            "manufacturer",
            "service provider",
            "trader",
        ],

        "purchase_preference": [
            "purchase preference",
            "mii",
            "make in india",
            "local supplier",
        ],

        "allowed_suppliers": [
            "class 1",
            "class 2",
            "local supplier",
            "make in india",
            "mii",
        ],

        "technical_clarification": [
            "technical clarification",
            "clarifications during technical evaluation",
        ],

        "auto_extension_days": [
            "number of days for which bid would be auto",
            "auto extended",
            "automatic bid extension",
        ],

        "auto_extension_count": [
            "auto extension count",
            "number of auto extension",
        ],
    }

    wanted = keyword_map.get(
        question_type,
        [],
    )

    selected = []

    for result in results:

        text = combined_text(result)

        if any(
            normalize(keyword) in text
            for keyword in wanted
        ):
            selected.append(result)

    return selected


# ============================================================
# SELLER DOCUMENTS
# ============================================================

def answer_documents_required(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    for result in results:

        field = normalize(
            get_field(result)
        )

        if "document required from seller" not in field:
            continue

        value = get_value(result)

        if not value:
            continue

        parts = re.split(
            r"\*?\s*in case any bidder",
            value,
            maxsplit=1,
            flags=re.IGNORECASE,
        )

        checklist = parts[0].strip()

        items = [
            item.strip()
            for item in checklist.split(",")
            if item.strip()
        ]

        lines = [
            "The documents explicitly required from the seller are:"
        ]

        for item in items:

            lines.append(
                f"- {item}"
            )

        if len(parts) > 1:

            exemption = parts[1].strip()

            lines.append("")
            lines.append(
                "Additional condition:"
            )

            lines.append(
                "- In case any bidder "
                + exemption
            )

        return "\n".join(lines)

    return None


# ============================================================
# EXPERIENCE
# ============================================================

def answer_past_experience(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    relevant = []

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)

        if not value:
            continue

        if (
            "experience criteria" in field
            or "years of past experience" in field
            or "proof for past experience" in field
            or "project experience" in field
        ):
            relevant.append(result)

    if not relevant:
        return None

    lines = [
        "The past experience requirements are:"
    ]

    seen = set()

    for result in relevant:

        value = get_value(result)

        key = normalize(value)

        if not value or key in seen:
            continue

        seen.add(key)

        if len(value) > 1800:
            value = (
                value[:1800].rstrip()
                + "..."
            )

        lines.append(
            f"- {value}"
        )

    return "\n".join(lines)


# ============================================================
# TURNOVER
# ============================================================

def answer_turnover(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)

        if not value:
            continue

        if "average annual turnover" in field:

            return (
                "The minimum average annual turnover is "
                f"{value}."
            )

    for result in results:

        text = get_text(result)

        match = re.search(
            r"Minimum Average Annual Turnover.*?\|\s*([^\n]+)",
            text,
            flags=re.IGNORECASE,
        )

        if match:

            return (
                "The minimum average annual turnover is "
                f"{match.group(1).strip()}."
            )

    return None


# ============================================================
# WARRANTY
# ============================================================

def answer_warranty(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    relevant = []

    for result in results:

        text = combined_text(result)

        if "warranty" in text:
            relevant.append(result)

    if not relevant:
        return None

    lines = [
        "The warranty requirements are:"
    ]

    seen = set()

    for result in relevant:

        text = (
            get_value(result)
            or get_text(result)
        )

        key = normalize(text)

        if not text or key in seen:
            continue

        seen.add(key)

        if len(text) > 1400:
            text = (
                text[:1400].rstrip()
                + "..."
            )

        lines.append(
            f"- {text}"
        )

    return "\n".join(lines)


# ============================================================
# CERTIFICATES
# ============================================================

def answer_certificates(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    relevant = []

    for result in results:

        text = combined_text(result)

        if any(
            term in text
            for term in [
                "bis licence",
                "type test",
                "approval certificate",
                "iso 9001",
                "certificate",
            ]
        ):
            relevant.append(result)

    if not relevant:
        return None

    lines = [
        "The certificates and certifications mentioned in the tender are:"
    ]

    seen = set()

    for result in relevant:

        value = (
            get_value(result)
            or get_text(result)
        )

        key = normalize(value)

        if not value or key in seen:
            continue

        seen.add(key)

        sentences = re.split(
            r"(?<=[.!?])\s+",
            value,
        )

        selected = [
            sentence.strip()
            for sentence in sentences
            if any(
                term in normalize(sentence)
                for term in [
                    "bis",
                    "type test",
                    "approval",
                    "iso 9001",
                    "certificate",
                ]
            )
        ]

        if selected:

            for sentence in selected[:5]:

                lines.append(
                    f"- {sentence}"
                )

        else:

            if len(value) > 900:
                value = (
                    value[:900].rstrip()
                    + "..."
                )

            lines.append(
                f"- {value}"
            )

    return "\n".join(lines)


# ============================================================
# EMD EXEMPTION
# ============================================================

def answer_emd_exemption(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    relevant = []

    for result in results:

        field = normalize(
            get_field(result)
        )

        text = combined_text(result)

        # Do NOT use EMD amount as exemption answer.
        if "emd amount" in field:
            continue

        if (
            "emd exemption" in text
            or (
                "emd" in text
                and "exemption" in text
            )
        ):
            relevant.append(result)

    if not relevant:
        return None

    lines = [
        "The EMD exemption conditions are:"
    ]

    seen = set()

    for result in relevant:

        source = (
            get_value(result)
            or get_text(result)
        )

        if not source:
            continue

        match = re.search(
            r"emd exemption\s*:\s*(.*?)(?=\n[A-Za-z].*?\||$)",
            source,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:

            source = match.group(1).strip()

        else:

            match = re.search(
                r"emd exemption.{0,1600}",
                source,
                flags=re.IGNORECASE | re.DOTALL,
            )

            if match:
                source = match.group(0).strip()

        key = normalize(source)

        if not source or key in seen:
            continue

        seen.add(key)

        if len(source) > 1600:
            source = (
                source[:1600].rstrip()
                + "..."
            )

        lines.append(
            f"- {source}"
        )

    return "\n".join(lines)


# ============================================================
# PURCHASE PREFERENCE
# ============================================================

def answer_purchase_preference(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    """
    Deterministic extraction.

    We do NOT send this to Qwen because the tender already
    contains explicit structured values.
    """

    preference_value = None
    max_percentage = None
    preference_result = None
    max_percentage_result = None

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)

        if not value:
            continue

        # ----------------------------------------------------
        # Purchase Preference to MII sellers
        # ----------------------------------------------------

        if (
            "purchase preference to mii sellers" in field
            or (
                "purchase preference" in field
                and "mii sellers" in field
            )
        ):

            preference_value = value
            preference_result = result

        # ----------------------------------------------------
        # Maximum percentage of bid quantity
        # ----------------------------------------------------

        if (
            "maximum percentage of bid quantity"
            in field
            and (
                "mii" in field
                or "purchase preference" in field
            )
        ):

            max_percentage = value
            max_percentage_result = result

    # --------------------------------------------------------
    # If structured fields were found
    # --------------------------------------------------------

    if preference_value is not None:

        lines = [
            "The purchase preference under the MII policy is:"
        ]

        lines.append(
            f"- Purchase preference to MII sellers: "
            f"up to L1 + {preference_value}%."
        )

        if max_percentage is not None:

            lines.append(
                f"- Maximum percentage of bid quantity "
                f"for MII purchase preference: "
                f"{max_percentage}%."
            )

        return "\n".join(lines)

    # --------------------------------------------------------
    # Raw text fallback
    # --------------------------------------------------------

    for result in results:

        text = get_text(result)

        match = re.search(
            r"Purchase Preference to MII sellers.*?"
            r"L1\+X%.*?\|\s*(\d+)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if match:

            preference_value = match.group(1)

            lines = [
                "The purchase preference under the MII policy is:",
                (
                    "- Purchase preference to MII sellers: "
                    f"up to L1 + {preference_value}%."
                ),
            ]

            max_match = re.search(
                r"Maximum Percentage of Bid quantity.*?"
                r"MII purchase preference\s*\|\s*(\d+)",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )

            if max_match:

                lines.append(
                    "- Maximum percentage of bid quantity "
                    "for MII purchase preference: "
                    f"{max_match.group(1)}%."
                )

            return "\n".join(lines)

    return None


# ============================================================
# ALLOWED SUPPLIERS
# ============================================================

def answer_allowed_suppliers(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    """
    Deterministic extraction of the explicit supplier
    participation requirement.
    """

    supplier_result = None

    for result in results:

        field = normalize(
            get_field(result)
        )

        text = combined_text(result)

        # ----------------------------------------------------
        # Explicit structured field
        # ----------------------------------------------------

        if (
            "allow participation only from class 1/class 2"
            in field
        ):
            supplier_result = result
            break

        # ----------------------------------------------------
        # Sometimes OCR creates slightly different field text
        # ----------------------------------------------------

        if (
            "allow participation only from class 1/class 2"
            in text
        ):
            supplier_result = result
            break

    if supplier_result:

        field = get_field(
            supplier_result
        )

        value = get_value(
            supplier_result
        )

        lines = [
            "The suppliers allowed to participate are:",
            (
                "- Class 1 and Class 2 local suppliers, "
                "as per the applicable Public Procurement "
                "(Preference to Make in India) order."
            ),
        ]

        if value:
            lines.append(
                f"- Compliance: {value}"
            )

        return "\n".join(lines)

    # --------------------------------------------------------
    # Raw text fallback
    # --------------------------------------------------------

    for result in results:

        text = get_text(result)

        match = re.search(
            r"Allow participation only from "
            r"Class 1/Class 2 local suppliers.*?"
            r"(?:\n|$)",
            text,
            flags=re.IGNORECASE,
        )

        if match:

            statement = match.group(0).strip()

            return (
                "The suppliers allowed to participate are:\n"
                "- Class 1 and Class 2 local suppliers, "
                "as stated in the tender.\n"
                f"- Tender condition: {statement}"
            )

    # --------------------------------------------------------
    # More general fallback
    # --------------------------------------------------------

    has_class1 = False
    has_class2 = False
    has_local = False

    for result in results:

        text = combined_text(result)

        if "class 1" in text:
            has_class1 = True

        if "class 2" in text:
            has_class2 = True

        if "local supplier" in text:
            has_local = True

    if has_class1 and has_class2 and has_local:

        return (
            "The suppliers allowed to participate are:\n"
            "- Class 1 and Class 2 local suppliers."
        )

    return None


# ============================================================
# TECHNICAL CLARIFICATION
# ============================================================

def answer_technical_clarification(
    results: List[Dict[str, Any]],
) -> Optional[str]:

    for result in results:

        field = normalize(
            get_field(result)
        )

        value = get_value(result)

        if (
            value
            and "time allowed for technical clarifications"
            in field
        ):
            return value

    for result in results:

        text = get_text(result)

        match = re.search(
            r"Time allowed for Technical Clarifications during technical evaluation\s*\|\s*([^\n]+)",
            text,
            flags=re.IGNORECASE,
        )

        if match:
            return match.group(1).strip()

    return None


# ============================================================
# AUTO EXTENSION
# ============================================================

def answer_auto_extension(
    results: List[Dict[str, Any]],
    question_type: str,
) -> Optional[str]:

    # --------------------------------------------------------
    # COUNT
    # --------------------------------------------------------

    if question_type == "auto_extension_count":

        for result in results:

            field = normalize(
                get_field(result)
            )

            value = get_value(result)

            if (
                value
                and (
                    "auto extension count" in field
                    or "number of auto extension count"
                    in field
                )
            ):
                return value

        for result in results:

            text = get_text(result)

            match = re.search(
                r"Number of Auto Extension count\s*\|\s*(\d+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:
                return match.group(1)

    # --------------------------------------------------------
    # DAYS
    # --------------------------------------------------------

    if question_type == "auto_extension_days":

        for result in results:

            field = normalize(
                get_field(result)
            )

            value = get_value(result)

            if (
                value
                and (
                    "number of days for which bid would be auto"
                    in field
                    or "auto extended" in field
                )
            ):
                return value

        for result in results:

            text = get_text(result)

            match = re.search(
                r"Number of days for which Bid would be auto\s*-\s*extended\s*\|\s*([^\n]+)",
                text,
                flags=re.IGNORECASE,
            )

            if match:
                return match.group(1).strip()

    return None


# ============================================================
# QWEN SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are a Tender Document Question Answering Assistant.

Answer questions ONLY from the supplied tender context.

STRICT RULES:

1. Use only the supplied context.
2. Never use outside knowledge.
3. Never invent or guess.
4. Preserve numbers, dates, amounts and units exactly.
5. If the answer is not supported by the context, say:
   "The information is not available in the retrieved tender documents."
6. Do not confuse different fields.
7. Do not answer an EMD exemption question with the EMD amount.
8. Do not answer a document-required question using unrelated information.
9. Do not mix information from another tender.
10. Give a direct answer.
11. Do not mention retrieval, FAISS, embeddings, RAG,
    prompts, models, or internal implementation.
12. Do not add information that is not present in the context.
13. If the context contains FIELD and VALUE relevant to
    the question, use that VALUE exactly.
14. For list questions, include all clearly supported items.
15. Do not omit important percentages, limits, dates, or categories.
"""


# ============================================================
# QWEN GENERATION
# ============================================================

def generate_from_context(
    question: str,
    context: str,
    short_answer: bool = False,
) -> str:

    if not context.strip():
        return NOT_AVAILABLE

    if short_answer:

        instruction = """
Return ONLY the exact answer value from the context.
Do not explain.
Do not add a sentence.
"""

    else:

        instruction = """
Answer the question directly and concisely.
If the answer contains multiple requirements,
use bullet points.
Include all relevant information supported
by the context.
"""

    user_prompt = f"""
QUESTION:
{question}

TENDER CONTEXT:
{context}

{instruction}
"""

    try:

        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            options={
                "temperature": 0,
                "num_predict": MAX_GENERATION_TOKENS,
            },
        )

        answer = response["message"]["content"]

        answer = clean_answer(answer)

        if not answer:
            return NOT_AVAILABLE

        return answer

    except Exception as exc:

        print(
            f"\nWarning: Qwen generation failed: {exc}"
        )

        return NOT_AVAILABLE


# ============================================================
# FALLBACK RETRIEVAL
# ============================================================

def fallback_retrieve(
    question: str,
    question_type: str,
) -> List[Dict[str, Any]]:

    fallback_queries = {

        "purchase_preference": [
            "Purchase Preference to MII sellers availabele upto price within L1+X%",
            "Maximum Percentage of Bid quantity for MII purchase preference",
            "MII purchase preference Make in India local suppliers",
        ],

        "allowed_suppliers": [
            "Allow participation only from Class 1/Class 2 local suppliers",
            "Class 1 Class 2 local suppliers Make in India",
            "Which local suppliers are allowed to participate",
        ],

        "emd_exemption": [
            "EMD EXEMPTION valid supporting document MSE manufacturers service providers traders",
        ],

        "technical_clarification": [
            "Time allowed for Technical Clarifications during technical evaluation",
        ],

        "auto_extension_count": [
            "Number of Auto Extension count",
        ],

        "auto_extension_days": [
            "Number of days for which Bid would be auto-extended",
        ],
    }

    queries = fallback_queries.get(
        question_type,
        [],
    )

    for fallback_question in queries:

        try:

            retrieval = retrieve(
                fallback_question
            )

            if isinstance(retrieval, dict):

                results = retrieval.get(
                    "results",
                    [],
                )

            elif isinstance(retrieval, list):

                results = retrieval

            else:

                results = []

            if results:
                return results

        except Exception:
            continue

    return []


# ============================================================
# MAIN ANSWER ROUTER
# ============================================================

def answer_question(
    question: str,
) -> Dict[str, Any]:

    question = question.strip()

    bid_number = detect_bid_number(
        question
    )

    # --------------------------------------------------------
    # BID NUMBER REQUIRED
    # --------------------------------------------------------

    if not bid_number:

        return {
            "question": question,
            "answer": (
                "Please provide the bid number "
                "(for example, GEM/2026/B/7442665) "
                "so I can identify the correct tender."
            ),
            "results": [],
            "query_type": "missing_bid_number",
        }

    # --------------------------------------------------------
    # QUESTION TYPE
    # --------------------------------------------------------

    question_type = detect_question_type(
        question
    )

    # --------------------------------------------------------
    # RETRIEVE
    # --------------------------------------------------------

    try:

        retrieval = retrieve(
            question
        )

        if isinstance(retrieval, dict):

            results = retrieval.get(
                "results",
                [],
            )

        elif isinstance(retrieval, list):

            results = retrieval

        else:

            results = []

    except Exception as exc:

        return {
            "question": question,
            "answer": f"Retrieval failed: {exc}",
            "results": [],
            "query_type": "retrieval_error",
        }

    if not isinstance(results, list):
        results = []

    # --------------------------------------------------------
    # FALLBACK RETRIEVAL
    # --------------------------------------------------------

    if not results and question_type in {
        "purchase_preference",
        "allowed_suppliers",
        "emd_exemption",
        "technical_clarification",
        "auto_extension_count",
        "auto_extension_days",
    }:

        fallback_results = fallback_retrieve(
            question,
            question_type,
        )

        if fallback_results:
            results = fallback_results

    # --------------------------------------------------------
    # EXACT STRUCTURED QUESTIONS
    # --------------------------------------------------------

    structured_types = {
        "emd_amount",
        "bid_opening",
        "bid_end",
        "bid_validity",
        "total_quantity",
        "bid_type",
        "auto_extension_count",
        "auto_extension_days",
        "technical_clarification",
    }

    if question_type in structured_types:

        result = answer_exact_structured(
            results,
            question_type,
        )

        if result:

            value = direct_answer(
                result
            )

            if value:

                return {
                    "question": question,
                    "answer": clean_answer(value),
                    "results": [result],
                    "query_type": question_type,
                }

    # --------------------------------------------------------
    # SPECIALIZED ANSWERS
    # --------------------------------------------------------

    answer = None
    used_results = results

    # --------------------------------------------------------
    # DOCUMENTS REQUIRED
    # --------------------------------------------------------

    if question_type == "documents_required":

        answer = answer_documents_required(
            results
        )

        relevant = [
            result
            for result in results
            if (
                "document required from seller"
                in normalize(
                    get_field(result)
                )
            )
        ]

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # EXPERIENCE
    # --------------------------------------------------------

    elif question_type == "past_experience":

        answer = answer_past_experience(
            results
        )

        relevant = collect_relevant_results(
            results,
            question_type,
        )

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # TURNOVER
    # --------------------------------------------------------

    elif question_type == "turnover":

        answer = answer_turnover(
            results
        )

        relevant = collect_relevant_results(
            results,
            question_type,
        )

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # WARRANTY
    # --------------------------------------------------------

    elif question_type == "warranty":

        answer = answer_warranty(
            results
        )

        relevant = collect_relevant_results(
            results,
            question_type,
        )

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # CERTIFICATES
    # --------------------------------------------------------

    elif question_type == "certificates":

        answer = answer_certificates(
            results
        )

        relevant = collect_relevant_results(
            results,
            question_type,
        )

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # EMD EXEMPTION
    # --------------------------------------------------------

    elif question_type == "emd_exemption":

        answer = answer_emd_exemption(
            results
        )

        relevant = collect_relevant_results(
            results,
            question_type,
        )

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # PURCHASE PREFERENCE
    # --------------------------------------------------------

    elif question_type == "purchase_preference":

        # IMPORTANT:
        # Deterministic. No Qwen.
        answer = answer_purchase_preference(
            results
        )

        relevant = collect_relevant_results(
            results,
            question_type,
        )

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # ALLOWED SUPPLIERS
    # --------------------------------------------------------

    elif question_type == "allowed_suppliers":

        # IMPORTANT:
        # Deterministic. No Qwen.
        answer = answer_allowed_suppliers(
            results
        )

        relevant = collect_relevant_results(
            results,
            question_type,
        )

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # TECHNICAL CLARIFICATION
    # --------------------------------------------------------

    elif question_type == "technical_clarification":

        answer = answer_technical_clarification(
            results
        )

        relevant = collect_relevant_results(
            results,
            question_type,
        )

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # AUTO EXTENSION
    # --------------------------------------------------------

    elif question_type in {
        "auto_extension_days",
        "auto_extension_count",
    }:

        answer = answer_auto_extension(
            results,
            question_type,
        )

        relevant = collect_relevant_results(
            results,
            question_type,
        )

        if relevant:
            used_results = relevant

    # --------------------------------------------------------
    # IF NO SPECIALIZED ANSWER
    # USE QWEN
    # --------------------------------------------------------

    if not answer:

        context = build_context(
            results
        )

        answer = generate_from_context(
            question,
            context,
        )

    # --------------------------------------------------------
    # RETURN
    # --------------------------------------------------------

    return {
        "question": question,
        "answer": clean_answer(answer),
        "results": used_results,
        "query_type": question_type,
    }


# ============================================================
# SOURCE METADATA
# ============================================================

def get_source_metadata(
    result: Dict[str, Any],
) -> Dict[str, str]:

    chunk = get_chunk(result)

    return {
        "bid": str(
            result.get("bid_number")
            or result.get("bid")
            or chunk.get("bid_number")
            or chunk.get("bid")
            or ""
        ),

        "field": get_field(result),

        "value": get_value(result),

        "chunk": get_chunk_id(result),

        "section": str(
            result.get("section")
            or chunk.get("section")
            or ""
        ),

        "subsection": str(
            result.get("subsection")
            or chunk.get("subsection")
            or ""
        ),

        "page_start": str(
            result.get("page_start")
            or chunk.get("page_start")
            or ""
        ),

        "page_end": str(
            result.get("page_end")
            or chunk.get("page_end")
            or ""
        ),
    }


# ============================================================
# SOURCE FORMATTER
# ============================================================

def format_sources(
    results: List[Dict[str, Any]],
) -> str:

    if not results:
        return ""

    lines = []

    seen = set()
    index = 1

    for result in results:

        metadata = get_source_metadata(
            result
        )

        chunk_id = metadata["chunk"]

        if chunk_id and chunk_id in seen:
            continue

        if chunk_id:
            seen.add(chunk_id)

        lines.append(
            f"[{index}]"
        )

        if metadata["bid"]:

            lines.append(
                f"Bid: {metadata['bid']}"
            )

        if metadata["section"]:

            lines.append(
                f"Section: {metadata['section']}"
            )

        if metadata["subsection"]:

            lines.append(
                f"Subsection: {metadata['subsection']}"
            )

        if (
            metadata["page_start"]
            and metadata["page_end"]
        ):

            lines.append(
                f"Pages: "
                f"{metadata['page_start']}-"
                f"{metadata['page_end']}"
            )

        elif metadata["page_start"]:

            lines.append(
                f"Page: {metadata['page_start']}"
            )

        if metadata["field"]:

            lines.append(
                f"Field: {metadata['field']}"
            )

        if metadata["value"]:

            lines.append(
                f"Value: {metadata['value']}"
            )

        if metadata["chunk"]:

            lines.append(
                f"Chunk: {metadata['chunk']}"
            )

        lines.append("")

        index += 1

    return "\n".join(
        lines
    ).strip()


# ============================================================
# PRINT ANSWER
# ============================================================

def print_answer(
    response: Dict[str, Any],
) -> None:

    print()
    print("=" * 80)
    print("FINAL ANSWER")
    print("=" * 80)

    print(
        response.get(
            "answer",
            "",
        )
    )

    results = response.get(
        "results",
        [],
    )

    if results:

        print()
        print("=" * 80)
        print("SOURCES")
        print("=" * 80)

        print(
            format_sources(
                results
            )
        )


# ============================================================
# INTERACTIVE MODE
# ============================================================

def main() -> None:

    print("=" * 80)
    print("TENDER RAG - QWEN3-4B")
    print("=" * 80)
    print()

    print(
        "Ask a question about a tender."
    )

    print(
        "Press ENTER without typing anything to exit."
    )

    print()

    while True:

        try:

            question = input(
                "Question: "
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

            print(
                "\nExiting..."
            )
            break

        response = answer_question(
            question
        )

        print_answer(
            response
        )

        print()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()