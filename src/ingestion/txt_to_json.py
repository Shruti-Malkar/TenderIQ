import argparse
import json
import re
from pathlib import Path


# ============================================================
# DEFAULT PATHS
# ============================================================

DEFAULT_INPUT = "data/metadata/combined_extracted.txt"
DEFAULT_OUTPUT = "data/metadata/combined_extracted.json"


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    """
    Clean spaces/newlines without changing the actual content.
    """

    if text is None:
        return ""

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove OCR control characters
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        "",
        text
    )

    # Normalize spaces
    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# NORMALIZE JSON KEY
# ============================================================

def normalize_key(key):
    """
    Convert:

        Bid End Date/Time

    into:

        bid_end_date_time
    """

    key = clean_text(key)

    # Remove OCR junk at beginning
    key = re.sub(
        r"^[^A-Za-z0-9]+",
        "",
        key
    )

    # Replace special characters
    key = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        key
    )

    # Remove duplicate underscores
    key = re.sub(
        r"_+",
        "_",
        key
    )

    key = key.strip("_")

    return key.lower()


# ============================================================
# CHECK IF LINE IS A TIME / DATE / NUMBER VALUE
# ============================================================

def looks_like_value(line):
    """
    Prevent values such as:

        24-06-2026 15:00:00

    from being treated as keys.
    """

    line = line.strip()

    if not line:
        return False

    # Date
    if re.fullmatch(
        r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}",
        line
    ):
        return True

    # Date + time
    if re.fullmatch(
        r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
        r"\s+\d{1,2}:\d{2}(?::\d{2})?",
        line
    ):
        return True

    # Time
    if re.fullmatch(
        r"\d{1,2}:\d{2}(?::\d{2})?",
        line
    ):
        return True

    # Percentage
    if re.fullmatch(
        r"\d+(?:\.\d+)?\s*%",
        line
    ):
        return True

    # Pure number
    if re.fullmatch(
        r"[\d,]+(?:\.\d+)?",
        line
    ):
        return True

    # Yes / No
    if line.lower() in {
        "yes",
        "no",
        "true",
        "false"
    }:
        return True

    # Days / Years / Months
    if re.search(
        r"\b(?:days?|years?|months?)\b",
        line,
        re.IGNORECASE
    ):
        return True

    # Amount / money
    if re.search(
        r"(?:₹|rs\.?|inr)",
        line,
        re.IGNORECASE
    ):
        return True

    return False


# ============================================================
# BID NUMBER
# ============================================================

def find_bid_number(text):
    """
    Find Bid Number from page text.
    """

    patterns = [

        r"\bBid\s+Number\s*:\s*"
        r"([A-Za-z0-9/_\-]+)",

        r"\bBid\s+No\.?\s*:\s*"
        r"([A-Za-z0-9/_\-]+)",

        r"\bBid\s*Number\s*[:\-]\s*"
        r"([A-Za-z0-9/_\-]+)"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:
            return match.group(1).strip()

    return None


# ============================================================
# PAGE DETECTION
# ============================================================

def find_pages(lines):
    """
    Detect:

        PAGE 1
        PAGE 2
        PAGE 3
        ...
    """

    pages = []

    for index, line in enumerate(lines):

        match = re.fullmatch(
            r"\s*PAGE\s+(\d+)\s*",
            line,
            re.IGNORECASE
        )

        if match:

            pages.append(
                (
                    index,
                    int(match.group(1))
                )
            )

    return pages


# ============================================================
# TECHNICAL PAGE INFORMATION
# ============================================================

def get_method(lines):
    """
    Get:

        METHOD: PyMuPDF+GLM-OCR-image-1
    """

    for line in lines:

        match = re.match(
            r"^\s*METHOD\s*:\s*(.+)$",
            line,
            re.IGNORECASE
        )

        if match:

            return match.group(1).strip()

    return None


def get_image_count(lines):
    """
    Get:

        IMAGES: 2
    """

    for line in lines:

        match = re.match(
            r"^\s*IMAGES?\s*:\s*(\d+)",
            line,
            re.IGNORECASE
        )

        if match:

            return int(
                match.group(1)
            )

    return 0


# ============================================================
# IGNORE TECHNICAL LINES
# ============================================================

def is_technical_line(line):
    """
    Lines belonging to the extraction process,
    not tender information.
    """

    line = line.strip()

    if not line:
        return True

    if re.fullmatch(
        r"PAGE\s+\d+",
        line,
        re.IGNORECASE
    ):
        return True

    if re.match(
        r"^METHOD\s*:",
        line,
        re.IGNORECASE
    ):
        return True

    if re.match(
        r"^IMAGES?\s*:",
        line,
        re.IGNORECASE
    ):
        return True

    # Separator
    if re.fullmatch(
        r"[-=]{20,}",
        line
    ):
        return True

    return False


# ============================================================
# NORMALIZE PAGE LINES
# ============================================================

def get_content_lines(page_lines):
    """
    Remove PAGE/METHOD/IMAGES/separators.

    Everything else is retained.
    """

    result = []

    for line in page_lines:

        if is_technical_line(line):
            continue

        line = clean_text(line)

        if line:
            result.append(line)

    return result


# ============================================================
# KNOWN LABELS
# ============================================================

# These labels occur frequently in GeM tender documents.
# We use them to correctly identify label/value relationships.

KNOWN_LABELS = [

    # --------------------------------------------------------
    # BID
    # --------------------------------------------------------

    "Bid Details",
    "Bid End Date/Time",
    "Bid opening date/time",
    "Date/Time",
    "Bid Offer Validity",
    "Bid Offer Validity (from date of closing)",
    "Validity (From End Date)",
    "Bid Type",
    "Bid to RA enabled",
    "Bid Number",
    "Dated",

    # --------------------------------------------------------
    # ORGANIZATION
    # --------------------------------------------------------

    "Ministry/State Name",
    "Department Name",
    "Organization Name",
    "Office Name",

    # --------------------------------------------------------
    # ITEM
    # --------------------------------------------------------

    "Total Quantity",
    "Item Category",
    "GeMARPTS Searched",
    "Strings used in GeMARPTS",
    "Searched in GeMARPTS",
    "Result generated in GeMARPTS",
    "Categories selected for notification",

    # --------------------------------------------------------
    # ELIGIBILITY
    # --------------------------------------------------------

    "Minimum Average Annual Turnover",
    "Minimum Average Annual Turnover of the bidder",
    "Minimum Average Annual Turnover of the bidder (For 3 Years)",
    "Minimum average annual tonnage",
    "Past Experience",
    "Past Experience Required",
    "Years of Past Experience Required",
    "MSE Relaxation",
    "Startup Relaxation",

    # --------------------------------------------------------
    # EMD
    # --------------------------------------------------------

    "EMD Amount",
    "Beneficiary",

    # --------------------------------------------------------
    # EPBG
    # --------------------------------------------------------

    "ePBG",
    "ePBG Percentage",
    "Required duration of ePBG",
    "ePBG Duration",

    # --------------------------------------------------------
    # INSPECTION
    # --------------------------------------------------------

    "Inspection Required",
    "Type of Inspection",
    "Inspection Agency",

    # --------------------------------------------------------
    # PREFERENCE
    # --------------------------------------------------------

    "MSE Purchase Preference",
    "MII Purchase Preference",
    "MII Purchase Preference Percentage",
    "Maximum Percentage of Bid Quantity",

    # --------------------------------------------------------
    # APPROVAL
    # --------------------------------------------------------

    "Name of Competent Authority",
    "Designation of Competent Authority",
    "Department / Division of Competent Authority",
    "CA Approval Number",
    "Competent Authority Approval Date",

    # --------------------------------------------------------
    # PRE-BID
    # --------------------------------------------------------

    "Pre-Bid Date/Time",
    "Pre-Bid Venue",
    "Pre-Bid Meeting",

    # --------------------------------------------------------
    # DELIVERY
    # --------------------------------------------------------

    "Delivery Days",
    "Delivery Period",
    "Delivery Location",

    # --------------------------------------------------------
    # CONSIGNEE
    # --------------------------------------------------------

    "Consignee",
    "Reporting/Officer",

    # --------------------------------------------------------
    # EXPERIENCE
    # --------------------------------------------------------

    "Past Project Experience",
    "Single order of at least",
    "Two orders of at least",
    "Three orders of at least",

    # --------------------------------------------------------
    # WARRANTY
    # --------------------------------------------------------

    "Warranty",
    "Product Support",
    "Warranty Period",

    # --------------------------------------------------------
    # PAYMENT
    # --------------------------------------------------------

    "Payment Terms",
    "Payment Mode",

    # --------------------------------------------------------
    # TECHNICAL
    # --------------------------------------------------------

    "Technical Specifications",
    "Technical Parameters",
    "Specification",
    "Parameter",

    # --------------------------------------------------------
    # OTHER
    # --------------------------------------------------------

    "Scope of supply",
    "Scope of Supply",
    "Buyer Added Terms",
    "Buyer Added Bid Specific ATC",
    "Special Terms and Conditions"
]


# ============================================================
# LABEL MATCHING
# ============================================================

def match_known_label(line):
    """
    Check whether a line is a known tender label.
    """

    normalized_line = re.sub(
        r"\s+",
        " ",
        line.strip().lower()
    )

    # Longest labels first
    labels = sorted(
        KNOWN_LABELS,
        key=len,
        reverse=True
    )

    for label in labels:

        normalized_label = re.sub(
            r"\s+",
            " ",
            label.strip().lower()
        )

        if normalized_line == normalized_label:

            return label

    return None


# ============================================================
# GENERIC LABEL DETECTION
# ============================================================

def looks_like_label(line):
    """
    Determine whether a line is probably a field label.

    Important:
    Date/time/number values are NEVER considered labels.
    """

    line = line.strip()

    if not line:
        return False

    # --------------------------------------------------------
    # Known label
    # --------------------------------------------------------

    if match_known_label(line):
        return True

    # --------------------------------------------------------
    # Never treat these as labels
    # --------------------------------------------------------

    if looks_like_value(line):
        return False

    # --------------------------------------------------------
    # URL
    # --------------------------------------------------------

    if re.match(
        r"^(https?://|www\.)",
        line,
        re.IGNORECASE
    ):
        return False

    # --------------------------------------------------------
    # Long paragraph = probably value
    # --------------------------------------------------------

    if len(line) > 180:
        return False

    # --------------------------------------------------------
    # Sentence ending punctuation
    # --------------------------------------------------------

    if (
        re.search(
            r"[.!?]$",
            line
        )
        and
        len(line.split()) > 8
    ):
        return False

    # --------------------------------------------------------
    # OCR text containing obvious sentence
    # --------------------------------------------------------

    if len(line.split()) > 20:
        return False

    return True


# ============================================================
# PARSE LABEL : VALUE ON SAME LINE
# ============================================================

def split_inline_pair(line):
    """
    Detect:

        Bid Number: GEM/2026/B/7442665

    But DO NOT detect:

        24-06-2026 15:00:00

    as a key-value pair.
    """

    # Bid number is special because it contains :
    match = re.match(
        r"^(Bid\s+Number|Bid\s+No\.?)\s*:\s*(.+)$",
        line,
        re.IGNORECASE
    )

    if match:

        return (
            match.group(1).strip(),
            match.group(2).strip()
        )

    # Generic colon
    match = re.match(
        r"^([A-Za-z][A-Za-z0-9 /()&.,%+\-]{1,120})"
        r"\s*:\s*(.+)$",
        line
    )

    if not match:
        return None

    key = match.group(1).strip()
    value = match.group(2).strip()

    # Avoid treating a time/date as a key
    if looks_like_value(key):
        return None

    return key, value


# ============================================================
# ADD FIELD
# ============================================================

def add_field(
    fields,
    key,
    value
):
    """
    Add a key-value pair.

    If the same key occurs more than once,
    preserve all values as a list.
    """

    key = normalize_key(
        key
    )

    value = clean_text(
        value
    )

    if not key or not value:
        return

    if key in fields:

        if not isinstance(
            fields[key],
            list
        ):

            fields[key] = [
                fields[key]
            ]

        fields[key].append(
            value
        )

    else:

        fields[key] = value


# ============================================================
# PARSE PAGE INTO KEY-VALUE PAIRS
# ============================================================

def parse_page_fields(lines):
    """
    Convert the page into key-value pairs.

    Example:

        Bid End Date/Time
        24-06-2026 15:00:00

    becomes:

        "bid_end_date_time":
            "24-06-2026 15:00:00"

    Multiline values are joined together.
    """

    fields = {}

    i = 0

    while i < len(lines):

        current = lines[i].strip()

        if not current:

            i += 1
            continue

        # ----------------------------------------------------
        # SAME-LINE KEY : VALUE
        # ----------------------------------------------------

        inline_pair = split_inline_pair(
            current
        )

        if inline_pair:

            key, value = inline_pair

            add_field(
                fields,
                key,
                value
            )

            i += 1
            continue

        # ----------------------------------------------------
        # CURRENT LINE AS LABEL
        # ----------------------------------------------------

        if looks_like_label(
            current
        ):

            key = current

            values = []

            j = i + 1

            while j < len(lines):

                next_line = lines[j].strip()

                if not next_line:
                    j += 1
                    continue

                # --------------------------------------------
                # If next line is clearly another label,
                # stop collecting current value.
                # --------------------------------------------

                if looks_like_label(
                    next_line
                ):

                    # If we have already collected a value,
                    # this is the next key.
                    if values:
                        break

                # --------------------------------------------
                # If next line is another inline pair,
                # definitely new field.
                # --------------------------------------------

                if split_inline_pair(
                    next_line
                ):

                    if values:
                        break

                # --------------------------------------------
                # Add as value
                # --------------------------------------------

                values.append(
                    next_line
                )

                j += 1

                # --------------------------------------------
                # Normally one label has one value.
                #
                # But continue when the value is clearly
                # multiline.
                # --------------------------------------------

                if len(values) >= 1:

                    # If next line is clearly another label,
                    # loop will stop next iteration.

                    pass

            if values:

                add_field(
                    fields,
                    key,
                    " ".join(values)
                )

                i = j
                continue

        # ----------------------------------------------------
        # Otherwise preserve information as an "other" field
        # ----------------------------------------------------

        i += 1

    return fields


# ============================================================
# SPECIAL FIXES FOR COMMON GE M TEXT
# ============================================================

def improve_fields(fields):
    """
    Apply corrections for known tender extraction patterns.
    """

    # --------------------------------------------------------
    # Bid end date
    # --------------------------------------------------------

    if "bid_end_date_time" not in fields:

        for key in list(fields.keys()):

            if (
                "bid_end" in key
                and
                "date" in key
            ):

                fields[
                    "bid_end_date_time"
                ] = fields[key]

                break

    # --------------------------------------------------------
    # Bid opening date
    # --------------------------------------------------------

    if "bid_opening_date_time" not in fields:

        for key in list(fields.keys()):

            if (
                "bid_opening" in key
                or
                "opening_date" in key
            ):

                fields[
                    "bid_opening_date_time"
                ] = fields[key]

                break

    # --------------------------------------------------------
    # Item category
    # --------------------------------------------------------

    if "item_category" in fields:

        value = fields[
            "item_category"
        ]

        if isinstance(
            value,
            str
        ):

            fields[
                "item_category"
            ] = re.sub(
                r"\s+",
                " ",
                value
            )

    return fields


# ============================================================
# PROCESS ONE PAGE
# ============================================================

def process_page(
    page_number,
    page_lines,
    previous_bid
):

    # --------------------------------------------------------
    # Technical information
    # --------------------------------------------------------

    method = get_method(
        page_lines
    )

    image_count = get_image_count(
        page_lines
    )

    # --------------------------------------------------------
    # Actual tender lines
    # --------------------------------------------------------

    content_lines = get_content_lines(
        page_lines
    )

    content_text = "\n".join(
        content_lines
    )

    # --------------------------------------------------------
    # Bid number
    # --------------------------------------------------------

    bid_number = find_bid_number(
        content_text
    )

    if not bid_number:

        bid_number = previous_bid

    # --------------------------------------------------------
    # Extract key-value pairs
    # --------------------------------------------------------

    fields = parse_page_fields(
        content_lines
    )

    # --------------------------------------------------------
    # Improve common fields
    # --------------------------------------------------------

    fields = improve_fields(
        fields
    )

    # --------------------------------------------------------
    # Remove technical metadata from fields
    # --------------------------------------------------------

    fields.pop(
        "method",
        None
    )

    fields.pop(
        "images",
        None
    )

    # --------------------------------------------------------
    # Make sure bid number is present
    # --------------------------------------------------------

    if bid_number:

        fields[
            "bid_number"
        ] = bid_number

    # --------------------------------------------------------
    # Return
    # --------------------------------------------------------

    return {

        "page_no":
            page_number,

        "bid_no":
            bid_number,

        "method":
            method,

        "image_count":
            image_count,

        "data":
            fields
    }


# ============================================================
# CONVERT COMPLETE TXT
# ============================================================

def convert_txt_to_json(
    input_file,
    output_file
):

    input_file = Path(
        input_file
    )

    output_file = Path(
        output_file
    )

    # --------------------------------------------------------
    # Check input
    # --------------------------------------------------------

    if not input_file.exists():

        raise FileNotFoundError(
            f"TXT file not found:\n{input_file}"
        )

    # --------------------------------------------------------
    # Read TXT
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TXT → KEY-VALUE JSON")
    print("=" * 70)

    print(
        f"Input : {input_file}"
    )

    print(
        f"Output: {output_file}"
    )

    print("=" * 70)

    text = input_file.read_text(
        encoding="utf-8",
        errors="replace"
    )

    lines = text.splitlines()

    # --------------------------------------------------------
    # Find pages
    # --------------------------------------------------------

    page_positions = find_pages(
        lines
    )

    print(
        f"Pages found: {len(page_positions)}"
    )

    # ========================================================
    # NO PAGE MARKERS
    # ========================================================

    if not page_positions:

        print(
            "No PAGE markers found."
        )

        bid_number = find_bid_number(
            text
        )

        content_lines = [
            line
            for line in lines
            if not is_technical_line(line)
        ]

        fields = parse_page_fields(
            content_lines
        )

        fields = improve_fields(
            fields
        )

        if bid_number:

            fields[
                "bid_number"
            ] = bid_number

        result = {

            "document_name":
                input_file.name,

            "total_pages":
                1,

            "pages": [

                {
                    "page_no": 1,

                    "bid_no":
                        bid_number,

                    "method": None,

                    "image_count": 0,

                    "data": fields
                }
            ]
        }

    # ========================================================
    # PAGE-BY-PAGE
    # ========================================================

    else:

        pages = []

        previous_bid = None

        for index, (
            start,
            page_number
        ) in enumerate(
            page_positions
        ):

            # ------------------------------------------------
            # End of page
            # ------------------------------------------------

            if (
                index + 1
                < len(page_positions)
            ):

                end = page_positions[
                    index + 1
                ][0]

            else:

                end = len(lines)

            # ------------------------------------------------
            # Page lines
            # ------------------------------------------------

            page_lines = lines[
                start:end
            ]

            print(
                f"Processing page "
                f"{page_number}..."
            )

            page_data = process_page(
                page_number,
                page_lines,
                previous_bid
            )

            # ------------------------------------------------
            # Remember bid
            # ------------------------------------------------

            if page_data[
                "bid_no"
            ]:

                previous_bid = page_data[
                    "bid_no"
                ]

            pages.append(
                page_data
            )

        result = {

            "document_name":
                input_file.name,

            "total_pages":
                len(pages),

            "pages":
                pages
        }

    # ========================================================
    # SAVE
    # ========================================================

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4
        )

    # ========================================================
    # DONE
    # ========================================================

    print()
    print("=" * 70)
    print("JSON CREATED SUCCESSFULLY")
    print("=" * 70)

    print(
        f"Total pages: "
        f"{result['total_pages']}"
    )

    print(
        f"Output file:"
    )

    print(
        output_file
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Convert existing combined_extracted.txt "
            "into key-value JSON. "
            "No PDF or OCR is used."
        )
    )

    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="Path to combined_extracted.txt"
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Path to output JSON"
    )

    args = parser.parse_args()

    try:

        convert_txt_to_json(
            args.input,
            args.output
        )

    except FileNotFoundError as error:

        print(
            f"\n[ERROR] {error}"
        )

    except Exception as error:

        print(
            f"\n[ERROR] {error}"
        )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()