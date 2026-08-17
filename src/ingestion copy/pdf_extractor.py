"""
PDF Text + OCR Extraction Module

This module:
1. Opens a PDF using PyMuPDF.
2. Extracts selectable/digital text page by page.
3. Detects pages with missing/short text.
4. Detects pages containing images.
5. Renders pages at high resolution for OCR.
6. Uses Tesseract OCR through pytesseract.
7. Avoids unnecessary duplicate text.
8. Preserves page numbers and extraction methods.
9. Saves results as JSON and TXT.

This module is designed for later integration
with the Tender Document QA / RAG pipeline.
"""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

# Number of characters below which a page is considered
# potentially scanned/image-based.
MIN_TEXT_LENGTH = 30

# OCR rendering resolution.
# 300 DPI provides good OCR quality for tender documents.
OCR_DPI = 300

# Default OCR language.
#
# English:
#     eng
#
# English + Hindi:
#     eng+hin
#
# English + Hindi + Marathi:
#     eng+hin+mar
#
OCR_LANGUAGE = "eng"


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text: str) -> str:
    """
    Clean extracted PDF/OCR text.

    Important tender information such as:
    - numbers
    - dates
    - currency
    - percentages
    - tender numbers
    - special characters

    is preserved.

    We only remove unnecessary whitespace and blank lines.
    """

    if not text:
        return ""

    # Normalize line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    cleaned_lines = []

    for line in text.split("\n"):

        # Replace tabs and repeated spaces with one space.
        line = re.sub(r"[ \t]+", " ", line)

        # Remove spaces from beginning/end of line.
        line = line.strip()

        # Preserve non-empty lines.
        if line:
            cleaned_lines.append(line)

    # Reconstruct text.
    text = "\n".join(cleaned_lines)

    # Prevent excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# CHECK WHETHER PDF TEXT IS SUFFICIENT
# ============================================================

def is_text_sufficient(text: str) -> bool:
    """
    Determine whether normal PDF text extraction
    produced enough meaningful content.

    Short or empty text may indicate:
    - scanned PDF
    - image-based page
    - unreadable PDF text layer
    """

    if not text:
        return False

    text = clean_text(text)

    if len(text) < MIN_TEXT_LENGTH:
        return False

    # Count useful alphanumeric characters.
    alphanumeric_count = sum(
        character.isalnum()
        for character in text
    )

    return alphanumeric_count >= MIN_TEXT_LENGTH


# ============================================================
# EXTRACT DIGITAL PDF TEXT
# ============================================================

def extract_pdf_text(page) -> str:
    """
    Extract selectable/digital text from one PDF page
    using PyMuPDF.
    """

    try:
        text = page.get_text("text")

        if not text:
            return ""

        return clean_text(text)

    except Exception as error:
        print(
            f"[WARNING] Could not extract PDF text: {error}"
        )

        return ""


# ============================================================
# DETECT IMAGES ON PAGE
# ============================================================

def page_has_images(page) -> bool:
    """
    Check whether a PDF page contains embedded images.

    This is useful because a page may contain:
    - normal selectable text
    - images containing additional text
    """

    try:
        images = page.get_images(full=True)

        return len(images) > 0

    except Exception as error:
        print(
            f"[WARNING] Could not inspect page images: {error}"
        )

        return False


# ============================================================
# RENDER PDF PAGE
# ============================================================

def render_page(page, dpi: int = OCR_DPI):
    """
    Render a PDF page as a high-resolution PIL image.

    PyMuPDF's default resolution is approximately 72 DPI.
    """

    try:

        # Convert requested DPI into a zoom factor.
        zoom = dpi / 72

        matrix = fitz.Matrix(
            zoom,
            zoom
        )

        pixmap = page.get_pixmap(
            matrix=matrix,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [pixmap.width, pixmap.height],
            pixmap.samples
        )

        return image

    except Exception as error:

        print(
            f"[ERROR] Could not render page: {error}"
        )

        return None


# ============================================================
# OCR PAGE
# ============================================================

def ocr_page(
    image,
    language: str = OCR_LANGUAGE
) -> str:
    """
    Run Tesseract OCR on a rendered page image.

    Language can be:
        eng
        eng+hin
        eng+hin+mar
    """

    if image is None:
        return ""

    try:

        text = pytesseract.image_to_string(
            image,
            lang=language
        )

        return clean_text(text)

    except pytesseract.TesseractNotFoundError:

        raise RuntimeError(
            "Tesseract OCR was not found. "
            "Install Tesseract and add it to the "
            "Windows PATH."
        )

    except pytesseract.TesseractError as error:

        raise RuntimeError(
            f"Tesseract OCR error: {error}"
        )

    except Exception as error:

        print(
            f"[ERROR] OCR failed: {error}"
        )

        return ""


# ============================================================
# NORMALIZE TEXT FOR COMPARISON
# ============================================================

def normalize_for_comparison(text: str) -> str:
    """
    Normalize text only for duplicate detection.

    This does NOT modify the actual extracted text.
    """

    text = text.lower()

    # Remove whitespace.
    text = re.sub(r"\s+", "", text)

    # Keep letters and numbers.
    text = "".join(
        character
        for character in text
        if character.isalnum()
    )

    return text


# ============================================================
# CHECK DUPLICATE TEXT
# ============================================================

def is_duplicate_text(
    pdf_text: str,
    ocr_text: str
) -> bool:
    """
    Check whether OCR text is essentially the same
    as already extracted PDF text.
    """

    if not pdf_text or not ocr_text:
        return False

    pdf_normalized = normalize_for_comparison(
        pdf_text
    )

    ocr_normalized = normalize_for_comparison(
        ocr_text
    )

    if not pdf_normalized or not ocr_normalized:
        return False

    # Exact normalized match.
    if pdf_normalized == ocr_normalized:
        return True

    # Calculate similarity.
    similarity = SequenceMatcher(
        None,
        pdf_normalized,
        ocr_normalized
    ).ratio()

    return similarity >= 0.90


# ============================================================
# REMOVE OCR LINES THAT ALREADY EXIST IN PDF TEXT
# ============================================================

def merge_pdf_and_ocr_text(
    pdf_text: str,
    ocr_text: str
) -> str:
    """
    Combine PDF text and OCR text while trying to avoid
    duplicate information.

    OCR often recognizes the normal digital text again
    when the entire page is rendered.

    Therefore, only OCR lines that are not already present
    in the PDF text are added.
    """

    if not pdf_text:
        return clean_text(ocr_text)

    if not ocr_text:
        return clean_text(pdf_text)

    # If the entire OCR result is essentially duplicate,
    # keep only PDF text.
    if is_duplicate_text(
        pdf_text,
        ocr_text
    ):
        return clean_text(pdf_text)

    pdf_lines = [
        line.strip()
        for line in pdf_text.split("\n")
        if line.strip()
    ]

    ocr_lines = [
        line.strip()
        for line in ocr_text.split("\n")
        if line.strip()
    ]

    unique_ocr_lines = []

    for ocr_line in ocr_lines:

        ocr_normalized = normalize_for_comparison(
            ocr_line
        )

        if not ocr_normalized:
            continue

        duplicate = False

        for pdf_line in pdf_lines:

            pdf_normalized = normalize_for_comparison(
                pdf_line
            )

            if not pdf_normalized:
                continue

            similarity = SequenceMatcher(
                None,
                pdf_normalized,
                ocr_normalized
            ).ratio()

            if similarity >= 0.85:
                duplicate = True
                break

        if not duplicate:
            unique_ocr_lines.append(
                ocr_line
            )

    if not unique_ocr_lines:
        return clean_text(pdf_text)

    combined = (
        pdf_text
        + "\n\n"
        + "\n".join(unique_ocr_lines)
    )

    return clean_text(combined)


# ============================================================
# PROCESS ONE PAGE
# ============================================================

def process_page(
    page,
    page_number: int,
    language: str
) -> dict:
    """
    Process one PDF page.

    Returns:
        {
            "page": page_number,
            "method": "...",
            "text": "..."
        }
    """

    print(
        f"Processing page {page_number}..."
    )

    # --------------------------------------------------------
    # Step 1: Extract normal PDF text
    # --------------------------------------------------------

    pdf_text = extract_pdf_text(page)

    # --------------------------------------------------------
    # Step 2: Check whether page contains images
    # --------------------------------------------------------

    has_images = page_has_images(page)

    # --------------------------------------------------------
    # Step 3: Decide whether OCR is required
    # --------------------------------------------------------

    needs_ocr = (
        not is_text_sufficient(pdf_text)
        or has_images
    )

    # --------------------------------------------------------
    # If page has sufficient digital text and no images,
    # no OCR is necessary.
    # --------------------------------------------------------

    if not needs_ocr:

        return {
            "page": page_number,
            "method": "pdf_text",
            "text": pdf_text
        }

    # --------------------------------------------------------
    # Step 4: Render page for OCR
    # --------------------------------------------------------

    image = render_page(page)

    if image is None:

        # If rendering fails but PDF text exists,
        # keep whatever text was extracted.
        return {
            "page": page_number,
            "method": "pdf_text",
            "text": pdf_text
        }

    # --------------------------------------------------------
    # Step 5: Perform OCR
    # --------------------------------------------------------

    ocr_text = ocr_page(
        image,
        language=language
    )

    # --------------------------------------------------------
    # Step 6: Decide final extraction method
    # --------------------------------------------------------

    if pdf_text and ocr_text:

        if is_duplicate_text(
            pdf_text,
            ocr_text
        ):

            final_text = pdf_text
            method = "pdf_text"

        else:

            final_text = merge_pdf_and_ocr_text(
                pdf_text,
                ocr_text
            )

            method = "pdf_text+ocr"

    elif ocr_text:

        final_text = ocr_text
        method = "ocr"

    else:

        final_text = pdf_text
        method = "pdf_text"

    return {
        "page": page_number,
        "method": method,
        "text": clean_text(final_text)
    }


# ============================================================
# PROCESS COMPLETE PDF
# ============================================================

def process_pdf(
    pdf_path: str,
    language: str = OCR_LANGUAGE
) -> dict:
    """
    Process a complete PDF page by page.

    Returns a dictionary suitable for JSON storage.
    """

    pdf_path = Path(pdf_path)

    # --------------------------------------------------------
    # Check file
    # --------------------------------------------------------

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if not pdf_path.is_file():

        raise FileNotFoundError(
            f"Input path is not a file: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":

        raise ValueError(
            "Input file must have a .pdf extension."
        )

    # --------------------------------------------------------
    # Open PDF using PyMuPDF
    # --------------------------------------------------------

    try:

        document = fitz.open(
            str(pdf_path)
        )

    except Exception as error:

        raise RuntimeError(
            f"Invalid or corrupted PDF: {error}"
        )

    if document.page_count == 0:

        document.close()

        raise RuntimeError(
            "PDF contains no pages."
        )

    pages = []

    try:

        # ----------------------------------------------------
        # Process every page
        # ----------------------------------------------------

        for page_index in range(
            document.page_count
        ):

            page_number = page_index + 1

            try:

                page = document[page_index]

                page_result = process_page(
                    page,
                    page_number,
                    language
                )

                pages.append(
                    page_result
                )

            except RuntimeError:

                # Tesseract installation errors should
                # be reported to the user.
                raise

            except Exception as error:

                # Do not allow one unreadable page to
                # completely destroy the extraction.
                print(
                    f"[WARNING] "
                    f"Could not process page "
                    f"{page_number}: {error}"
                )

                pages.append({
                    "page": page_number,
                    "method": "pdf_text",
                    "text": ""
                })

    finally:

        document.close()

    return {
        "document": pdf_path.name,
        "pages": pages
    }


# ============================================================
# SAVE JSON
# ============================================================

def save_json(
    data: dict,
    output_path: str
):
    """
    Save extracted page-wise data to JSON.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2
            )

    except Exception as error:

        raise RuntimeError(
            f"Could not save JSON output: {error}"
        )

    print(
        f"JSON saved: {output_path}"
    )


# ============================================================
# SAVE TXT
# ============================================================

def save_text(
    data: dict,
    output_path: str
):
    """
    Save page-wise extracted text to TXT.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                f"Document: {data['document']}\n"
            )

            file.write(
                "=" * 80
                + "\n\n"
            )

            for page in data["pages"]:

                file.write(
                    f"PAGE {page['page']}\n"
                )

                file.write(
                    f"METHOD: {page['method']}\n"
                )

                file.write(
                    "-" * 80
                    + "\n"
                )

                file.write(
                    page["text"]
                )

                file.write(
                    "\n\n"
                    + "=" * 80
                    + "\n\n"
                )

    except Exception as error:

        raise RuntimeError(
            f"Could not save TXT output: {error}"
        )

    print(
        f"TXT saved: {output_path}"
    )


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():
    """
    Command-line entry point.

    Example:

        python src/ingestion/pdf_extractor.py \
            --input data/combined/combined_tender.pdf
    """

    parser = argparse.ArgumentParser(
        description=(
            "Extract digital and OCR text from "
            "tender PDF documents."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input PDF"
    )

    parser.add_argument(
        "--json-output",
        default="data/metadata/extracted.json",
        help="Path for JSON output"
    )

    parser.add_argument(
        "--text-output",
        default="data/metadata/extracted.txt",
        help="Path for TXT output"
    )

    parser.add_argument(
        "--language",
        default=OCR_LANGUAGE,
        help=(
            "Tesseract language code. "
            "Examples: eng, eng+hin, eng+hin+mar"
        )
    )

    args = parser.parse_args()

    print("=" * 70)
    print("TENDER DOCUMENT PDF EXTRACTION")
    print("=" * 70)

    print(
        f"Input PDF : {args.input}"
    )

    print(
        f"OCR       : {args.language}"
    )

    try:

        # ----------------------------------------------------
        # Process PDF
        # ----------------------------------------------------

        extracted_data = process_pdf(
            args.input,
            language=args.language
        )

        # ----------------------------------------------------
        # Save JSON
        # ----------------------------------------------------

        save_json(
            extracted_data,
            args.json_output
        )

        # ----------------------------------------------------
        # Save TXT
        # ----------------------------------------------------

        save_text(
            extracted_data,
            args.text_output
        )

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        print("\nExtraction completed successfully.")

        print(
            f"Pages processed: "
            f"{len(extracted_data['pages'])}"
        )

    except FileNotFoundError as error:

        print(
            f"\n[ERROR] {error}"
        )

    except RuntimeError as error:

        print(
            f"\n[ERROR] {error}"
        )

    except ValueError as error:

        print(
            f"\n[ERROR] {error}"
        )

    except Exception as error:

        print(
            f"\n[UNEXPECTED ERROR] {error}"
        )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()