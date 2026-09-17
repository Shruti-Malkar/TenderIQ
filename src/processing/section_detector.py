"""
Section detection for tender documents.

FINAL CORRECTED VERSION

Design rules:
- Never discard table rows.
- Remove Hindi / Devanagari text before section detection.
- Do not globally merge sections with the same title.
- Preserve document locality and page order.
- Detect tender boundaries at PAGE boundaries.
- Keep content before the first BID number.
- Keep repeated fragments of the same BID together.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

try:
    from processing.english_filter import english_only
except ImportError:
    try:
        from src.processing.english_filter import english_only
    except ImportError:
        DEVANAGARI_PATTERN = re.compile(
            r"[\u0900-\u097F\uA8E0-\uA8FF]"
        )

        def english_only(text: Any) -> str:
            if text is None:
                return ""
            text = str(text)
            text = DEVANAGARI_PATTERN.sub(" ", text)
            text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
            text = text.replace("\u00A0", " ")
            text = re.sub(r"\s+", " ", text)
            return text.strip()


# ============================================================
# PATHS
# ============================================================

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

LAYOUT_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "layout"
    / "layout_elements.json"
)

CLEANED_FILE = (
    ROOT_DIR
    / "data"
    / "processed"
    / "cleaned"
    / "cleaned_text.json"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "data"
    / "processed"
    / "sections"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "sections.json"
)

INSPECT_MODE = (
    "--inspect" in sys.argv
    or "-v" in sys.argv
)


# ============================================================
# PATTERNS / CONSTANTS
# ============================================================

BID_PATTERN = re.compile(
    r"GEM\s*/\s*\d{4}\s*/\s*B\s*/\s*\d{5,}",
    re.IGNORECASE,
)

DEVANAGARI_PATTERN = re.compile(
    r"[\u0900-\u097F\uA8E0-\uA8FF]"
)

CLAUSE_PATTERN = re.compile(
    r"^\s*(?:\([a-z]\)|\([ivxlcdm]+\)|[A-Za-z]\)|[A-Za-z]\.|[ivxlcdm]+\.)\s+",
    re.IGNORECASE,
)


MAJOR_SECTIONS = {
    "general": "General",
    "bid document": "Bid Document",
    "bid details": "Bid Document",
    "technical specifications": "Technical Specifications",
    "office memorandum": "Office Memorandum",
    "non disclosure agreement": "Non Disclosure Agreement",
    "non-disclosure agreement": "Non Disclosure Agreement",
    "work breakdown": "Work Breakdown",
    "annexure a": "Annexure A",
    "environmental test sequence": "Environmental Test Sequence",
    "emi/emc tests": "EMI/EMC Tests",
    "vendor qualification criteria": "Vendor Qualification Criteria",
    "technical document": "Technical Document",
}

TRUE_HEADINGS = {
    "introduction": "Introduction",
    "scope of work": "Scope of Work",
    "payment terms": "Payment Terms",
    "penalties": "Penalties",
    "documentation": "Documentation",
    "deliverables": "Deliverables",
    "intellectual property right": "Intellectual Property Right",
    "miscellaneous work": "Miscellaneous work",
    "detail design review": "Detail Design Review (DDR)",
    "detail design review (ddr)": "Detail Design Review (DDR)",
    "preliminary design stage": "Preliminary design Stage (PDR)",
    "preliminary design stage (pdr)": "Preliminary design Stage (PDR)",
    "detailed design stage": "Detailed Design Stage (DDR)",
    "detailed design stage (ddr)": "Detailed Design Stage (DDR)",
    "firmware (complex electronic hardware (ceh)) documents":
        "Firmware (Complex Electronic Hardware (CEH)) documents",
    "software documents": "Software documents",
    "test equipment related documents": "Test equipment related documents",
    "inspection report": "Inspection Report",
    "material inspection report": "Material Inspection Report",
    "environmental test (entest) specifications":
        "Environmental Test (ENTEST) Specifications",
    "schedule of requirements part supply lot details":
        "Schedule of Requirements Part Supply Lot details",
    "technical capabilities": "Technical Capabilities",
    "quality project management capabilities":
        "Quality Project Management Capabilities",
    "financial capabilities": "Financial capabilities",
    "organizational capabilities": "Organizational capabilities",
    "manufacturing and infrastructure test facilities":
        "Manufacturing and Infrastructure Test Facilities",
    "annexure": "Annexure",
    "no license": "No License",
    "return of materials": "Return of Materials",
    "instruction to bidder": "Instruction To Bidder",
    "oem authorization letter": "OEM Authorization Letter",
    "special purchase conditions (spc) document":
        "Special Purchase Conditions (SPC) document",
    "age eligibility and legal capacity":
        "Age Eligibility and Legal Capacity",
}

STANDARD_HEADINGS = {
    "general terms and conditions on gem 4.0 (version 1.29)":
        "General Terms and Conditions on GeM 4.0 (Version 1.29)",
    "push button procurement": "Push Button Procurement",
}

GEM_METADATA_FIELDS = {
    "details of the competent authority for mse",
    "mse purchase preference",
    "mii purchase preference",
    "mii compliance",
    "beneficiary",
    "epbg detail",
    "emd detail",
    "pre bid detail(s)",
    "pre bid details",
    "procurement manager",
    "treds payment details",
    "gem availability report (gar)",
    "caution money deposit",
    "one bid per bidder",
    "complaints against specifications",
    "grievances redressal mechanism related to bid process",
    "buyer atc clause",
    "buyer added text based atc clauses",
    "buyer added bid specific atc",
    "buyer added bid specific terms and conditions",
    "buyer added bid specific additional scope of work",
}

INVALID_HEADINGS = {
    "generic",
    "certificate",
    "certificates",
    "inspection",
    "turnover",
    "rate",
    "rate contract",
    "warranty",
    "financial criteria",
    "past project experience",
    "scope of supply",
    "pieces",
    "pieces )",
    "output",
    "size",
    "device",
    "target",
    "platform",
    "weight",
    "connectors",
    "package",
    "item name",
    "quantity",
    "qty",
    "amount",
    "note",
    "notes",
    "description",
    "details",
    "restricted",
    "disclaimer",
}

SENTENCE_STARTERS = (
    "the ",
    "this ",
    "that ",
    "these ",
    "those ",
    "seller ",
    "buyer ",
    "bidder ",
    "vendor ",
    "supplier ",
    "contractor ",
    "service provider ",
    "shall ",
    "should ",
    "must ",
    "will ",
    "would ",
    "could ",
    "can ",
    "may ",
    "is ",
    "are ",
    "was ",
    "were ",
    "has ",
    "have ",
    "had ",
    "if ",
    "when ",
    "where ",
    "as per ",
    "in case ",
    "submit ",
    "provide ",
    "ensure ",
)


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text: Any) -> str:
    """
    Normalize text AND remove Hindi/Devanagari.

    This function is used throughout this file, so all text that
    reaches section detection is English-only.
    """

    if text is None:
        return ""

    text = english_only(text)

    text = text.replace("\x00", " ")
    text = re.sub(
        r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]",
        " ",
        text,
    )
    text = text.replace("\u00a0", " ")
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip(" |`'")


def normalize_key(text: Any) -> str:
    text = clean_text(text).lower()
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*:\s*$", "", text)
    text = re.sub(r"\s*[;,]\s*$", "", text)
    return text.strip()


# ============================================================
# ELEMENT HELPERS
# ============================================================

def get_page(element: Dict) -> int:
    for key in (
        "page_no",
        "page",
        "page_number",
        "page_start",
    ):
        value = element.get(key)

        if value is not None:
            try:
                return int(value)
            except (ValueError, TypeError):
                pass

    return 0


def get_bbox(
    element: Dict,
) -> Tuple[float, float, float, float]:

    bbox = element.get("bbox")

    if isinstance(bbox, dict):
        return (
            float(
                bbox.get(
                    "l",
                    bbox.get("x0", 0),
                )
                or 0
            ),
            float(
                bbox.get(
                    "t",
                    bbox.get("y0", 0),
                )
                or 0
            ),
            float(
                bbox.get(
                    "r",
                    bbox.get("x1", 0),
                )
                or 0
            ),
            float(
                bbox.get(
                    "b",
                    bbox.get("y1", 0),
                )
                or 0
            ),
        )

    return (0, 0, 0, 0)


def sanitize_element(
    element: Dict,
) -> Optional[Dict]:
    """
    Make a clean copy of an element.

    Hindi is removed from:
    - text
    - table cells
    - common string metadata fields

    Empty text elements are removed.
    """

    if not isinstance(element, dict):
        return None

    item = dict(element)

    if "text" in item:
        item["text"] = clean_text(
            item.get("text")
        )

    if isinstance(
        item.get("cells"),
        list,
    ):
        item["cells"] = [
            clean_text(cell)
            for cell in item["cells"]
            if clean_text(cell)
        ]

    # Some layout implementations store row data under
    # other string-valued keys. Clean only known textual fields.
    for key in (
        "label",
        "title",
        "heading",
        "caption",
    ):
        if key in item and isinstance(
            item[key],
            str,
        ):
            item[key] = clean_text(
                item[key]
            )

    text = item.get("text", "")

    if not text:
        # A table row may still contain useful cells.
        cells = item.get("cells", [])

        if cells:
            item["text"] = " | ".join(
                cell
                for cell in cells
                if cell
            )

    if not item.get("text", "").strip():
        return None

    return item


def sanitize_elements(
    elements: List[Dict],
) -> List[Dict]:

    result = []

    for element in elements:
        clean_element = sanitize_element(
            element
        )

        if clean_element is not None:
            result.append(
                clean_element
            )

    return result


def sort_elements(
    elements: List[Dict],
) -> List[Dict]:

    return sorted(
        elements,
        key=lambda e: (
            get_page(e),
            round(
                get_bbox(e)[1] / 6.0
            ) * 6.0,
            get_bbox(e)[0],
        ),
    )


# ============================================================
# BID NUMBER
# ============================================================

def extract_bid(
    text: str,
) -> Optional[str]:

    match = BID_PATTERN.search(
        text or ""
    )

    if not match:
        return None

    bid = re.sub(
        r"\s*/\s*",
        "/",
        match.group(0),
    )

    bid = re.sub(
        r"\s+",
        "",
        bid,
    )

    return bid.upper()


def find_bid_occurrences(
    elements: List[Dict],
) -> List[Tuple[int, str]]:

    occurrences = []

    for index, element in enumerate(
        elements
    ):

        bid = extract_bid(
            element.get(
                "text",
                "",
            )
        )

        if bid:
            occurrences.append(
                (index, bid)
            )

    return occurrences


# ============================================================
# NUMBERED HEADING
# ============================================================

def parse_numbered(text: str):

    text = clean_text(text)

    match = re.match(
        r"^\s*(\d{1,3}(?:\.\d{1,3})+)"
        r"(?:\.|\s*[\.:)])?\s+(.*?)\s*$",
        text,
    )

    if match:
        number = match.group(1).strip(".")
        return (
            number,
            clean_text(match.group(2)),
            len(number.split(".")),
        )

    match = re.match(
        r"^\s*(\d{1,3})(?:[\.:)]\s*|\s+)(.*?)\s*$",
        text,
    )

    if match:
        number = match.group(1)
        remainder = clean_text(
            match.group(2)
        )

        nested = re.match(
            r"^(\d{1,3})\s+(.*?)$",
            remainder,
        )

        if (
            nested
            and int(nested.group(1)) <= 99
        ):
            return (
                f"{number}.{nested.group(1)}",
                clean_text(
                    nested.group(2)
                ),
                2,
            )

        return (
            number,
            remainder,
            1,
        )

    return None


# ============================================================
# CLASSIFIERS
# ============================================================

def is_table_row(
    element: Dict,
) -> bool:

    return str(
        element.get(
            "type",
            "",
        )
    ).lower() in {
        "table_row",
        "tablerow",
    }


def is_key_value(
    text: str,
) -> bool:

    text = clean_text(text)

    if not text:
        return False

    if "|" in text:
        return True

    if ":" in text:

        left, right = text.split(
            ":",
            1,
        )

        if (
            left.strip()
            and right.strip()
        ):
            return True

    return False


def is_noise(
    text: str,
) -> bool:

    text = clean_text(text)

    if len(text) < 2:
        return True

    if re.fullmatch(
        r"[\W_]+",
        text,
    ):
        return True

    if re.fullmatch(
        r"(?:page\s*)?\d+"
        r"(?:\s*of\s*\d+)?",
        text,
        re.I,
    ):
        return True

    return False


def is_sentence_like(
    text: str,
) -> bool:

    text = clean_text(text)
    lower = text.lower()

    if any(
        lower.startswith(x)
        for x in SENTENCE_STARTERS
    ):
        return True

    if (
        text.endswith(
            (".", ";")
        )
        or text.count(",") >= 2
    ):
        return True

    return False


def is_true_numbered_heading(
    text: str,
) -> bool:

    parsed = parse_numbered(
        text
    )

    if not parsed:
        return False

    _, remainder, _ = parsed

    if not remainder:
        return False

    if (
        is_key_value(remainder)
        or is_sentence_like(remainder)
    ):
        return False

    if (
        len(remainder) > 120
        or len(remainder.split()) > 16
    ):
        return False

    key = normalize_key(
        remainder
    )

    if (
        key in INVALID_HEADINGS
        or key in GEM_METADATA_FIELDS
    ):
        return False

    return True


def detect_non_numbered_heading(
    element: Dict,
    text: str,
) -> Optional[str]:

    text = clean_text(text)

    if not text:
        return None

    if (
        is_table_row(element)
        or is_key_value(text)
        or is_noise(text)
    ):
        return None

    key = normalize_key(text)

    if (
        key in GEM_METADATA_FIELDS
        or key in INVALID_HEADINGS
    ):
        return None

    if key in TRUE_HEADINGS:
        return TRUE_HEADINGS[key]

    if key in STANDARD_HEADINGS:
        return STANDARD_HEADINGS[key]

    element_type = str(
        element.get(
            "type",
            "",
        )
    ).lower()

    heading_types = {
        "heading",
        "title",
        "subheading",
        "sectionheader",
        "section_header",
        "sub_header",
        "textitem",
    }

    if element_type not in heading_types:
        return None

    if is_sentence_like(text):
        return None

    if (
        len(text) > 100
        or len(text.split()) > 12
    ):
        return None

    if (
        "/" in text
        or ";" in text
        or text.endswith(":")
    ):
        return None

    return text.rstrip(
        " :;,"
    ).strip()


# ============================================================
# SECTION OBJECTS
# ============================================================

def create_section(
    title: str,
    section_id: str,
) -> Dict:

    return {
        "section_id": section_id,
        "title": title,
        "content": [],
        "subsections": [],
    }


def create_subsection(
    title: str,
    subsection_id: str,
    level: int,
) -> Dict:

    return {
        "subsection_id": subsection_id,
        "title": title,
        "level": level,
        "content": [],
    }


# ============================================================
# BUILD SECTIONS
# ============================================================

def build_sections(
    elements: List[Dict],
    tender_id: str,
) -> List[Dict]:

    sections: List[Dict] = []

    current_section: Optional[
        Dict
    ] = None

    current_subsection: Optional[
        Dict
    ] = None

    section_counter = 0
    subsection_counter = 0

    for element in sort_elements(
        elements
    ):

        text = clean_text(
            element.get(
                "text",
                "",
            )
        )

        if not text:
            continue

        key = normalize_key(
            text
        )

        # ----------------------------------------------------
        # Major section
        # ----------------------------------------------------

        major = MAJOR_SECTIONS.get(
            key
        )

        if major:

            section_counter += 1

            current_section = create_section(
                major,
                f"{tender_id}_section_"
                f"{section_counter:03d}",
            )

            sections.append(
                current_section
            )

            current_subsection = None

            continue

        # ----------------------------------------------------
        # Table row / field-value content
        # NEVER classify as heading.
        # ----------------------------------------------------

        if (
            is_table_row(element)
            or is_key_value(text)
        ):

            if current_section is None:

                section_counter += 1

                current_section = create_section(
                    "Bid Document",
                    f"{tender_id}_section_"
                    f"{section_counter:03d}",
                )

                sections.append(
                    current_section
                )

            if current_subsection is not None:

                current_subsection[
                    "content"
                ].append(
                    element
                )

            else:

                current_section[
                    "content"
                ].append(
                    element
                )

            continue

        # ----------------------------------------------------
        # Numbered subsection
        # ----------------------------------------------------

        if is_true_numbered_heading(
            text
        ):

            if current_section is None:

                section_counter += 1

                current_section = create_section(
                    "General",
                    f"{tender_id}_section_"
                    f"{section_counter:03d}",
                )

                sections.append(
                    current_section
                )

            number, remainder, level = (
                parse_numbered(text)
            )

            subsection_counter += 1

            current_subsection = (
                create_subsection(
                    f"{number}. {remainder}",
                    f"{current_section['section_id']}"
                    f"_subsection_"
                    f"{subsection_counter:03d}",
                    level,
                )
            )

            current_section[
                "subsections"
            ].append(
                current_subsection
            )

            continue

        # ----------------------------------------------------
        # Known non-numbered subsection
        # ----------------------------------------------------

        heading = detect_non_numbered_heading(
            element,
            text,
        )

        if heading:

            if current_section is None:

                section_counter += 1

                current_section = create_section(
                    "General",
                    f"{tender_id}_section_"
                    f"{section_counter:03d}",
                )

                sections.append(
                    current_section
                )

            subsection_counter += 1

            current_subsection = (
                create_subsection(
                    heading,
                    f"{current_section['section_id']}"
                    f"_subsection_"
                    f"{subsection_counter:03d}",
                    1,
                )
            )

            current_section[
                "subsections"
            ].append(
                current_subsection
            )

            continue

        # ----------------------------------------------------
        # Normal content
        # ----------------------------------------------------

        if current_section is None:

            section_counter += 1

            current_section = create_section(
                "General",
                f"{tender_id}_section_"
                f"{section_counter:03d}",
            )

            sections.append(
                current_section
            )

        if current_subsection is not None:

            current_subsection[
                "content"
            ].append(
                element
            )

        else:

            current_section[
                "content"
            ].append(
                element
            )

    return sections


# ============================================================
# TENDER BOUNDARIES
# ============================================================

def create_fragments(
    elements: List[Dict],
) -> List[Dict]:
    """
    Split the document into tender fragments.

    IMPORTANT:
    Tender boundaries are PAGE-BASED.

    If a new BID NUMBER is found on page 14, the previous
    tender ends at page 13 and the new tender starts at
    the beginning of page 14.

    This fixes the old problem where the same page could
    appear in both tender_001 and tender_002.

    Content before the first BID number is retained.
    """

    occurrences = find_bid_occurrences(
        elements
    )

    if not occurrences:

        return [
            {
                "bid_number": None,
                "elements": elements,
            }
        ]

    fragments: List[Dict] = []

    current_bid = occurrences[0][1]
    start_index = 0

    for occurrence_index in range(
        1,
        len(occurrences),
    ):

        bid_index, bid = occurrences[
            occurrence_index
        ]

        # Same bid number means this is a continuation
        # of the same tender.
        if bid == current_bid:
            continue

        new_bid_page = get_page(
            elements[bid_index]
        )

        # ----------------------------------------------------
        # Find the FIRST element on the new BID's page.
        # ----------------------------------------------------

        boundary_index = bid_index

        while (
            boundary_index > start_index
            and get_page(
                elements[
                    boundary_index - 1
                ]
            ) == new_bid_page
        ):

            boundary_index -= 1

        # ----------------------------------------------------
        # Previous tender
        # ----------------------------------------------------

        fragment_elements = elements[
            start_index:boundary_index
        ]

        if fragment_elements:

            fragments.append(
                {
                    "bid_number": current_bid,
                    "elements": fragment_elements,
                }
            )

        # ----------------------------------------------------
        # New tender begins at the start of its page.
        # ----------------------------------------------------

        current_bid = bid
        start_index = boundary_index

    # --------------------------------------------------------
    # Final tender
    # --------------------------------------------------------

    final_elements = elements[
        start_index:
    ]

    if final_elements:

        fragments.append(
            {
                "bid_number": current_bid,
                "elements": final_elements,
            }
        )

    return fragments


# ============================================================
# DUPLICATE HANDLING
# ============================================================

def content_fingerprint(
    element: Dict,
) -> str:

    text = normalize_key(
        element.get(
            "text",
            "",
        )
    )

    element_type = str(
        element.get(
            "type",
            "",
        )
    ).lower()

    return (
        f"{element_type}|{text}"
    )


def remove_exact_duplicate_elements(
    elements: List[Dict],
) -> List[Dict]:
    """
    Remove exact duplicate content within one tender only
    when the same text/type occurs on the same page.

    Page is intentionally part of the key so that repeated
    clauses on different pages are NOT deleted.
    """

    seen = set()
    result = []

    for element in elements:

        page = get_page(
            element
        )

        key = (
            page,
            content_fingerprint(
                element
            ),
        )

        if key in seen:
            continue

        seen.add(key)
        result.append(
            element
        )

    return result


def group_same_bids(
    fragments: List[Dict],
) -> List[Dict]:
    """
    Merge non-contiguous fragments belonging to the same BID.

    This is useful when the combined PDF contains a repeated
    copy of the same tender.
    """

    grouped = OrderedDict()

    for fragment in fragments:

        bid = fragment.get(
            "bid_number"
        )

        key = (
            bid.upper()
            if bid
            else "__UNKNOWN__"
        )

        if key not in grouped:

            grouped[key] = {
                "bid_number": bid,
                "fragments": [],
                "elements": [],
            }

        grouped[key][
            "fragments"
        ].append(
            fragment
        )

        grouped[key][
            "elements"
        ].extend(
            fragment[
                "elements"
            ]
        )

    return list(
        grouped.values()
    )


# ============================================================
# PAGE RANGE / STATISTICS
# ============================================================

def page_range(
    elements: List[Dict],
) -> Dict[str, Optional[int]]:

    pages = [
        get_page(e)
        for e in elements
        if get_page(e) > 0
    ]

    if not pages:

        return {
            "start": None,
            "end": None,
        }

    return {
        "start": min(pages),
        "end": max(pages),
    }


def calculate_statistics(
    sections: List[Dict],
) -> Dict[str, int]:

    major = len(sections)
    subsections = 0
    direct = 0
    sub_content = 0

    for section in sections:

        direct += len(
            section.get(
                "content",
                [],
            )
        )

        for subsection in section.get(
            "subsections",
            [],
        ):

            subsections += 1

            sub_content += len(
                subsection.get(
                    "content",
                    [],
                )
            )

    return {
        "major_sections": major,
        "subsections": subsections,
        "direct_content_elements": direct,
        "subsection_content_elements": sub_content,
        "total_structured_content_elements":
            direct + sub_content,
    }


# ============================================================
# LOAD
# ============================================================

def load_elements() -> List[Dict]:

    path = (
        LAYOUT_FILE
        if LAYOUT_FILE.exists()
        else CLEANED_FILE
    )

    if not path.exists():

        raise FileNotFoundError(
            "No layout input found.\n"
            f"Tried:\n{LAYOUT_FILE}\n"
            f"{CLEANED_FILE}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if isinstance(data, list):

        raw_elements = data

    elif isinstance(data, dict):

        raw_elements = None

        for key in (
            "elements",
            "content",
            "items",
        ):

            if isinstance(
                data.get(key),
                list,
            ):

                raw_elements = data[
                    key
                ]

                break

        if raw_elements is None:

            raise ValueError(
                f"Could not find element list "
                f"in {path}"
            )

    else:

        raise ValueError(
            f"Unsupported input format: "
            f"{type(data)}"
        )

    # --------------------------------------------------------
    # English-only sanitization
    # --------------------------------------------------------

    elements = sanitize_elements(
        raw_elements
    )

    return elements

def make_unique_tender_id(
    bid_number: Optional[str],
    fallback_index: int,
) -> str:
    """
    Generate a stable unique tender ID.

    For GeM tenders, the BID number is used so that the same
    tender gets the same ID even when processed separately.

    Example:
        GEM/2026/B/9313285
        ->
        tender_GEM_2026_B_9313285

    If a BID number is unavailable, fall back to the old
    sequential format.
    """

    if bid_number:
        clean_bid = re.sub(
            r"[^A-Za-z0-9]+",
            "_",
            bid_number.upper(),
        ).strip("_")

        if clean_bid:
            return f"tender_{clean_bid}"

    return f"tender_{fallback_index:03d}"

# ============================================================
# BUILD TENDERS
# ============================================================

def build_tenders(
    grouped: List[Dict],
) -> List[Dict]:

    tenders = []

    for index, group in enumerate(
        grouped,
        start=1,
    ):

        bid_number = group.get(
            "bid_number"
        )

        # --------------------------------------------------------
        # Generate a stable tender ID
        # --------------------------------------------------------

        tender_id = make_unique_tender_id(
            bid_number,
            index,
        )

        elements = (
            remove_exact_duplicate_elements(
                sort_elements(
                    group[
                        "elements"
                    ]
                )
            )
        )

        sections = build_sections(
            elements,
            tender_id,
        )

        tenders.append(
            {
                "tender_id":
                    tender_id,

                "bid_number":
                    bid_number,

                "page_range":
                    page_range(
                        elements
                    ),

                "source_fragments": [
                    {
                        "bid_number":
                            fragment.get(
                                "bid_number"
                            ),

                        "page_range":
                            page_range(
                                fragment.get(
                                    "elements",
                                    [],
                                )
                            ),

                        "element_count":
                            len(
                                fragment.get(
                                    "elements",
                                    [],
                                )
                            ),
                    }
                    for fragment
                    in group[
                        "fragments"
                    ]
                ],

                "statistics":
                    calculate_statistics(
                        sections
                    ),

                "sections":
                    sections,
            }
        )

    return tenders

# ============================================================
# VALIDATION
# ============================================================

def validate_no_hindi(
    tenders: List[Dict],
) -> int:
    """
    Verify that no Devanagari survived in the output.
    """

    violations = 0

    def check(value: Any):

        nonlocal violations

        if isinstance(value, str):

            if DEVANAGARI_PATTERN.search(
                value
            ):

                violations += 1

        elif isinstance(
            value,
            list,
        ):

            for item in value:
                check(item)

        elif isinstance(
            value,
            dict,
        ):

            for item in value.values():
                check(item)

    check(tenders)

    return violations


def validate_tender_boundaries(
    tenders: List[Dict],
) -> List[str]:
    """
    Detect overlapping page ranges between adjacent tenders.

    For page-aligned tender documents, adjacent tender ranges
    should not overlap.
    """

    problems = []

    for previous, current in zip(
        tenders,
        tenders[1:],
    ):

        prev_end = (
            previous[
                "page_range"
            ]["end"]
        )

        curr_start = (
            current[
                "page_range"
            ]["start"]
        )

        if (
            prev_end is not None
            and curr_start is not None
            and prev_end >= curr_start
        ):

            problems.append(
                f"Overlap: "
                f"{previous['tender_id']} "
                f"ends at page {prev_end}, "
                f"{current['tender_id']} "
                f"starts at page {curr_start}"
            )

    return problems


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    # ========================================================
    # COMMAND-LINE ARGUMENTS
    # ========================================================

    parser = argparse.ArgumentParser(
        description="Detect tender sections from layout elements."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to layout_elements.json"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path where sections.json will be saved"
    )

    args = parser.parse_args()

    input_file = Path(args.input).resolve()
    output_file = Path(args.output).resolve()

    # ========================================================
    # VALIDATE INPUT
    # ========================================================

    if not input_file.exists():
        raise FileNotFoundError(
            f"Layout file not found: {input_file}"
        )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 80)
    print(
        "ROBUST TENDER SECTION DETECTOR "
        "- ENGLISH ONLY"
    )
    print("=" * 80)

    print(
        "Input :",
        input_file,
    )

    print(
        "Output:",
        output_file,
    )

    # ========================================================
    # LOAD LAYOUT ELEMENTS
    # ========================================================

    # load_elements() currently uses the global
    # LAYOUT_FILE, so temporarily point it to our
    # requested input file.

    global LAYOUT_FILE
    LAYOUT_FILE = input_file

    elements = load_elements()

    print(
        "Loaded English-only elements:",
        len(elements),
    )

    elements = sort_elements(
        elements
    )

    # ========================================================
    # TENDER DETECTION
    # ========================================================

    fragments = create_fragments(
        elements
    )

    grouped = group_same_bids(
        fragments
    )

    print(
        "Tender fragments:",
        len(fragments),
    )

    print(
        "Unique bid groups:",
        len(grouped),
    )

    # ========================================================
    # BUILD SECTIONS
    # ========================================================

    tenders = build_tenders(
        grouped
    )

    # ========================================================
    # VALIDATE HINDI REMOVAL
    # ========================================================

    hindi_violations = (
        validate_no_hindi(
            tenders
        )
    )

    if hindi_violations:

        raise ValueError(
            "Hindi/Devanagari text remains "
            f"in {hindi_violations} output values."
        )

    print(
        "Hindi/Devanagari remaining: 0"
    )

    # ========================================================
    # VALIDATE TENDER BOUNDARIES
    # ========================================================

    boundary_problems = (
        validate_tender_boundaries(
            tenders
        )
    )

    if boundary_problems:

        print(
            "\nWARNING: tender boundary "
            "overlaps detected:"
        )

        for problem in boundary_problems:
            print(
                "  -",
                problem,
            )

    else:

        print(
            "Adjacent tender page ranges: OK"
        )

    # ========================================================
    # OUTPUT
    # ========================================================

    output = {
        "metadata": {
            "pipeline_stage":
                "section_detection",

            "method":
                "page_boundary_table_preserving_local_section_detection",

            "language":
                "English",

            "hindi_removed":
                True,

            "source_element_count":
                len(elements),

            "raw_tender_fragments":
                len(fragments),

            "unique_tenders":
                len(tenders),
        },

        "tenders":
            tenders,
    }

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        "\nSECTION DETECTION COMPLETE"
    )

    for tender in tenders:

        page_start = tender[
            "page_range"
        ]["start"]

        page_end = tender[
            "page_range"
        ]["end"]

        print(
            f"{tender['tender_id']} | "
            f"{tender['bid_number']} | "
            f"pages {page_start}-{page_end} | "
            f"sections "
            f"{len(tender['sections'])}"
        )

    print(
        "\nSaved:",
        output_file,
    )

if __name__ == "__main__":
    main()