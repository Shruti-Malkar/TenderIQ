"""
English-only text cleaning for Tender QA pipeline.

Purpose:
    Remove Hindi / Devanagari text while preserving:
    - English
    - numbers
    - dates
    - currency
    - percentages
    - punctuation
    - tender IDs
    - technical symbols
"""

from __future__ import annotations

import re
from typing import Any


# Devanagari blocks.
# Main Hindi Unicode block:
DEVANAGARI_PATTERN = re.compile(
    r"[\u0900-\u097F\uA8E0-\uA8FF]"
)


def remove_hindi(text: Any) -> str:
    """
    Remove Hindi/Devanagari characters.

    Example:

        "बोली बंद होने की तारीख / Bid End Date"
        
    becomes:

        "/ Bid End Date"
    """

    if text is None:
        return ""

    text = str(text)

    # Remove Hindi / Devanagari.
    text = DEVANAGARI_PATTERN.sub(" ", text)

    # Remove control characters.
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
        " ",
        text,
    )

    # Normalize whitespace.
    text = text.replace("\u00A0", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def english_only(text: Any) -> str:
    """
    Return cleaned English-only text.

    We remove Devanagari but DO NOT translate it.
    """

    return remove_hindi(text)


def contains_hindi(text: Any) -> bool:
    """
    Check whether text still contains Devanagari.
    """

    if text is None:
        return False

    return bool(
        DEVANAGARI_PATTERN.search(str(text))
    )


def assert_no_hindi(text: Any) -> None:
    """
    Raise an error if Hindi remains.
    """

    if contains_hindi(text):
        raise ValueError(
            "Hindi/Devanagari text still exists."
        )