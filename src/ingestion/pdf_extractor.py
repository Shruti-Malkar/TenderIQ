"""
============================================================
TENDER DOCUMENT PDF EXTRACTION
============================================================

Pipeline:

                    PDF
                     |
          +----------+----------+
          |                     |
    Normal PDF text       Embedded images
          |                     |
       PyMuPDF             Extract image
          |                     |
          |                 GLM-OCR
          |                     |
          +----------+----------+
                     |
                Merge text
                     |
              Hindi -> English
                     |
                English-only
                     |
                 TXT ONLY

OCR:
    GLM-OCR

PDF extraction:
    PyMuPDF

Translation:
    deep-translator

IMPORTANT:
    This file ONLY performs PDF extraction/OCR and creates TXT.

    JSON generation is NOT done here.

    JSON is generated separately using:
        txt_to_json.py
============================================================
"""


# ============================================================
# IMPORTS
# ============================================================

import argparse
import re
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from io import BytesIO

import fitz  # PyMuPDF
import torch

from PIL import Image

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText
)

from deep_translator import GoogleTranslator


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "zai-org/GLM-OCR"

# Rendering resolution for completely scanned pages.
OCR_DPI = 300

# If a page has less text than this and has no embedded image,
# treat it as potentially scanned.
MIN_TEXT_LENGTH = 30

# Maximum generated OCR tokens.
MAX_NEW_TOKENS = 2048

# Ignore extremely tiny images such as icons.
MIN_IMAGE_WIDTH = 100
MIN_IMAGE_HEIGHT = 50


# ============================================================
# OCR PROMPT
# ============================================================

OCR_PROMPT = """
Text Recognition:

Extract all visible text from this image.

Requirements:
- Extract all readable text.
- Preserve the original reading order.
- Preserve numbers, dates, headings and important punctuation.
- Do not summarize.
- Do not explain.
- Return only the text present in the image.
"""


# ============================================================
# GLOBAL GLM-OCR MODEL
# ============================================================

_processor = None
_model = None


# ============================================================
# LOAD GLM-OCR
# ============================================================

def load_glm_ocr():
    """
    Load GLM-OCR once.

    The model is downloaded the first time OCR is required.
    """

    global _processor
    global _model

    if (
        _processor is not None
        and _model is not None
    ):
        return _processor, _model

    print()
    print("Loading GLM-OCR model...")
    print(f"Model: {MODEL_NAME}")

    try:

        _processor = AutoProcessor.from_pretrained(
            MODEL_NAME
        )

        _model = AutoModelForImageTextToText.from_pretrained(
            MODEL_NAME,
            torch_dtype="auto",
            device_map="auto"
        )

        print("GLM-OCR loaded successfully.")

    except Exception as error:

        raise RuntimeError(
            f"Could not load GLM-OCR: {error}"
        )

    return _processor, _model


# ============================================================
# CLEAN TEXT
# ============================================================

def clean_text(text: str) -> str:
    """
    Clean unnecessary whitespace.

    Preserves:
        - numbers
        - dates
        - currency
        - percentages
        - tender numbers
        - punctuation
    """

    if not text:
        return ""

    text = text.replace(
        "\r\n",
        "\n"
    )

    text = text.replace(
        "\r",
        "\n"
    )

    # Remove control characters.
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        "",
        text
    )

    cleaned_lines = []

    for line in text.split("\n"):

        line = re.sub(
            r"[ \t]+",
            " ",
            line
        )

        line = line.strip()

        if line:
            cleaned_lines.append(
                line
            )

    text = "\n".join(
        cleaned_lines
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# ============================================================
# HINDI DETECTION
# ============================================================

def contains_hindi(text: str) -> bool:
    """
    Detect Devanagari characters.

    Unicode:
        U+0900 - U+097F
    """

    if not text:
        return False

    return bool(
        re.search(
            r"[\u0900-\u097F]",
            text
        )
    )


# ============================================================
# HINDI -> ENGLISH
# ============================================================

def translate_hindi_to_english(
    text: str
) -> str:
    """
    Translate lines containing Hindi/Devanagari
    into English.

    English lines are kept unchanged.
    """

    if not text:
        return ""

    if not contains_hindi(text):
        return text

    try:

        translator = GoogleTranslator(
            source="auto",
            target="en"
        )

    except Exception as error:

        print(
            "[WARNING] "
            f"Translator initialization failed: {error}"
        )

        return text

    translated_lines = []

    for line in text.split("\n"):

        line = line.strip()

        if not line:
            continue

        # ----------------------------------------------------
        # No Hindi
        # ----------------------------------------------------

        if not contains_hindi(line):

            translated_lines.append(
                line
            )

            continue

        # ----------------------------------------------------
        # Hindi detected
        # ----------------------------------------------------

        try:

            translated = translator.translate(
                line
            )

            if translated:

                translated_lines.append(
                    translated.strip()
                )

        except Exception as error:

            print(
                "[WARNING] "
                f"Translation failed: {error}"
            )

            # Keep original if translation fails.
            translated_lines.append(
                line
            )

    return "\n".join(
        translated_lines
    )


# ============================================================
# REMOVE REMAINING HINDI
# ============================================================

def remove_remaining_hindi(
    text: str
) -> str:
    """
    Remove any remaining Devanagari characters
    after translation.

    Translation happens first.

    This guarantees English-only final output.
    """

    if not text:
        return ""

    text = re.sub(
        r"[\u0900-\u097F]+",
        "",
        text
    )

    text = re.sub(
        r"[ \t]{2,}",
        " ",
        text
    )

    cleaned_lines = []

    for line in text.split("\n"):

        line = line.strip()

        if line:
            cleaned_lines.append(
                line
            )

    return "\n".join(
        cleaned_lines
    )


# ============================================================
# FINAL ENGLISH PROCESSING
# ============================================================

def convert_to_english(
    text: str
) -> str:
    """
    Final processing:

        text
          ↓
    detect Hindi
          ↓
    Hindi -> English
          ↓
    remove remaining Hindi
          ↓
    clean
    """

    if not text:
        return ""

    if contains_hindi(text):

        text = translate_hindi_to_english(
            text
        )

    text = remove_remaining_hindi(
        text
    )

    return clean_text(
        text
    )


# ============================================================
# PDF TEXT SUFFICIENCY
# ============================================================

def is_text_sufficient(
    text: str
) -> bool:
    """
    Determine whether a page has enough
    selectable PDF text.
    """

    if not text:
        return False

    text = clean_text(
        text
    )

    if len(text) < MIN_TEXT_LENGTH:
        return False

    alphanumeric_count = sum(
        character.isalnum()
        for character in text
    )

    return (
        alphanumeric_count
        >= MIN_TEXT_LENGTH
    )


# ============================================================
# EXTRACT NORMAL PDF TEXT
# ============================================================

def extract_pdf_text(
    page
) -> str:
    """
    Extract selectable/digital text
    using PyMuPDF.
    """

    try:

        text = page.get_text(
            "text"
        )

        if not text:
            return ""

        return clean_text(
            text
        )

    except Exception as error:

        print(
            "[WARNING] "
            f"PyMuPDF text extraction failed: "
            f"{error}"
        )

        return ""


# ============================================================
# GET EMBEDDED IMAGES
# ============================================================

def get_page_images(
    document,
    page
):
    """
    Extract embedded images from a PDF page.

    Returns:

        [
            {
                "index": ...,
                "xref": ...,
                "width": ...,
                "height": ...,
                "image": PIL.Image
            }
        ]
    """

    extracted_images = []

    try:

        image_list = page.get_images(
            full=True
        )

    except Exception as error:

        print(
            "[WARNING] "
            f"Could not inspect page images: "
            f"{error}"
        )

        return extracted_images

    for image_index, image_info in enumerate(
        image_list,
        start=1
    ):

        try:

            # ------------------------------------------------
            # Image XREF
            # ------------------------------------------------

            xref = image_info[0]

            # ------------------------------------------------
            # Extract image bytes
            # ------------------------------------------------

            image_data = document.extract_image(
                xref
            )

            if not image_data:
                continue

            image_bytes = image_data.get(
                "image"
            )

            if not image_bytes:
                continue

            # ------------------------------------------------
            # Convert bytes -> PIL
            # ------------------------------------------------

            image = Image.open(
                BytesIO(image_bytes)
            ).convert(
                "RGB"
            )

            width, height = image.size

            # ------------------------------------------------
            # Ignore tiny icons
            # ------------------------------------------------

            if (
                width < MIN_IMAGE_WIDTH
                or height < MIN_IMAGE_HEIGHT
            ):

                print(
                    f"  Image {image_index}: "
                    f"skipped "
                    f"({width}x{height})"
                )

                continue

            extracted_images.append(
                {
                    "index": image_index,
                    "xref": xref,
                    "width": width,
                    "height": height,
                    "image": image
                }
            )

        except Exception as error:

            print(
                f"[WARNING] "
                f"Could not extract image "
                f"{image_index}: {error}"
            )

    return extracted_images


# ============================================================
# RENDER COMPLETE PAGE
# ============================================================

def render_page(
    page,
    dpi: int = OCR_DPI
):
    """
    Render a complete PDF page into a PIL image.

    Used for scanned pages where there is no
    extractable embedded image.
    """

    try:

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
            [
                pixmap.width,
                pixmap.height
            ],
            pixmap.samples
        )

        return image

    except Exception as error:

        print(
            "[ERROR] "
            f"Could not render page: "
            f"{error}"
        )

        return None


# ============================================================
# SAVE TEMP IMAGE
# ============================================================

def save_temp_image(
    image
) -> str:
    """
    Save a PIL image temporarily.

    GLM-OCR reads the local image path.
    """

    temp_file = tempfile.NamedTemporaryFile(
        suffix=".png",
        delete=False
    )

    temp_path = temp_file.name

    temp_file.close()

    image.save(
        temp_path,
        format="PNG"
    )

    return temp_path


# ============================================================
# RUN GLM-OCR ON ONE IMAGE
# ============================================================

def glm_ocr_image(
    image,
    label="image"
) -> str:
    """
    Run GLM-OCR on one image.
    """

    if image is None:
        return ""

    processor, model = load_glm_ocr()

    temp_image_path = None

    try:

        print(
            f"    GLM-OCR reading {label}..."
        )

        # ----------------------------------------------------
        # Save image temporarily
        # ----------------------------------------------------

        temp_image_path = save_temp_image(
            image
        )

        # ----------------------------------------------------
        # GLM-OCR message
        # ----------------------------------------------------

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": temp_image_path
                    },
                    {
                        "type": "text",
                        "text": OCR_PROMPT
                    }
                ]
            }
        ]

        # ----------------------------------------------------
        # Prepare model inputs
        # ----------------------------------------------------

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        # ----------------------------------------------------
        # Move inputs to model
        # ----------------------------------------------------

        inputs = inputs.to(
            model.device
        )

        # ----------------------------------------------------
        # Remove unsupported input
        # ----------------------------------------------------

        inputs.pop(
            "token_type_ids",
            None
        )

        # ----------------------------------------------------
        # Run inference
        # ----------------------------------------------------

        with torch.inference_mode():

            generated_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS
            )

        # ----------------------------------------------------
        # Remove prompt tokens
        # ----------------------------------------------------

        input_length = (
            inputs["input_ids"].shape[1]
        )

        output_ids = generated_ids[
            0
        ][input_length:]

        # ----------------------------------------------------
        # Decode
        # ----------------------------------------------------

        output_text = processor.decode(
            output_ids,
            skip_special_tokens=True
        )

        return clean_text(
            output_text
        )

    except Exception as error:

        print(
            f"[ERROR] "
            f"GLM-OCR failed for {label}: "
            f"{error}"
        )

        return ""

    finally:

        if temp_image_path:

            try:

                Path(
                    temp_image_path
                ).unlink(
                    missing_ok=True
                )

            except Exception:
                pass


# ============================================================
# NORMALIZE TEXT FOR DUPLICATE CHECK
# ============================================================

def normalize_for_comparison(
    text: str
) -> str:
    """
    Normalize text only for duplicate comparison.
    """

    if not text:
        return ""

    text = text.lower()

    text = re.sub(
        r"\s+",
        "",
        text
    )

    text = "".join(
        character
        for character in text
        if character.isalnum()
    )

    return text


# ============================================================
# DUPLICATE CHECK
# ============================================================

def is_duplicate_text(
    text1: str,
    text2: str
) -> bool:
    """
    Determine whether two text blocks
    are essentially duplicates.
    """

    if not text1 or not text2:
        return False

    normalized_1 = (
        normalize_for_comparison(
            text1
        )
    )

    normalized_2 = (
        normalize_for_comparison(
            text2
        )
    )

    if not normalized_1:
        return False

    if not normalized_2:
        return False

    if normalized_1 == normalized_2:
        return True

    similarity = SequenceMatcher(
        None,
        normalized_1,
        normalized_2
    ).ratio()

    return similarity >= 0.90


# ============================================================
# MERGE TEXT
# ============================================================

def merge_text_blocks(
    existing_text: str,
    new_text: str
) -> str:
    """
    Add OCR text to existing text while avoiding
    duplicate OCR results.
    """

    existing_text = clean_text(
        existing_text
    )

    new_text = clean_text(
        new_text
    )

    if not existing_text:
        return new_text

    if not new_text:
        return existing_text

    # Entire block is duplicate.
    if is_duplicate_text(
        existing_text,
        new_text
    ):

        return existing_text

    existing_lines = [
        line.strip()
        for line in existing_text.split("\n")
        if line.strip()
    ]

    new_lines = [
        line.strip()
        for line in new_text.split("\n")
        if line.strip()
    ]

    unique_lines = []

    for new_line in new_lines:

        new_normalized = (
            normalize_for_comparison(
                new_line
            )
        )

        if not new_normalized:
            continue

        duplicate = False

        for existing_line in existing_lines:

            existing_normalized = (
                normalize_for_comparison(
                    existing_line
                )
            )

            if not existing_normalized:
                continue

            similarity = SequenceMatcher(
                None,
                existing_normalized,
                new_normalized
            ).ratio()

            if similarity >= 0.85:

                duplicate = True
                break

        if not duplicate:

            unique_lines.append(
                new_line
            )

    if not unique_lines:

        return existing_text

    return clean_text(
        existing_text
        + "\n\n"
        + "\n".join(unique_lines)
    )


# ============================================================
# BID NUMBER EXTRACTION
# ============================================================

def extract_bid_number(
    text: str
) -> str:
    """
    Extract the GeM Bid Number from page text.

    Example:
        Bid Number: GEM/2026/B/7442665

    Returns an empty string when no bid number is found.
    """

    if not text:
        return ""

    patterns = [
        r"\bBid\s+Number\s*:\s*"
        r"([A-Z0-9][A-Z0-9/_.-]+)",

        r"\bBid\s+Number\s+"
        r"([A-Z0-9][A-Z0-9/_.-]+)"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:

            return match.group(
                1
            ).strip()

    return ""


# ============================================================
# PROCESS ONE PAGE
# ============================================================

def process_page(
    document,
    page,
    page_number: int
) -> dict:
    """
    Process one PDF page.

    Logic:

    1. Extract normal PDF text.
    2. Find embedded images.
    3. OCR every useful embedded image.
    4. If no embedded images and PDF text is insufficient,
       OCR the complete page.
    5. Merge all text.
    6. Translate Hindi -> English.
    """

    print(
        f"Processing page {page_number}..."
    )

    # --------------------------------------------------------
    # STEP 1
    # Normal selectable PDF text
    # --------------------------------------------------------

    pdf_text = extract_pdf_text(
        page
    )

    # --------------------------------------------------------
    # STEP 2
    # Extract embedded images
    # --------------------------------------------------------

    images = get_page_images(
        document,
        page
    )

    # --------------------------------------------------------
    # STEP 3
    # Start with normal PDF text
    # --------------------------------------------------------

    combined_text = pdf_text

    methods = []

    if pdf_text:

        methods.append(
            "PyMuPDF"
        )

    # --------------------------------------------------------
    # STEP 4
    # OCR EMBEDDED IMAGES
    # --------------------------------------------------------

    if images:

        print(
            f"  Found {len(images)} "
            f"embedded image(s)."
        )

        for image_info in images:

            image_index = (
                image_info["index"]
            )

            width = image_info[
                "width"
            ]

            height = image_info[
                "height"
            ]

            print(
                f"  Image {image_index}: "
                f"{width}x{height}"
            )

            ocr_text = glm_ocr_image(
                image_info["image"],
                label=(
                    f"page {page_number}, "
                    f"image {image_index}"
                )
            )

            if ocr_text:

                combined_text = merge_text_blocks(
                    combined_text,
                    ocr_text
                )

                methods.append(
                    f"GLM-OCR-image-{image_index}"
                )

    # --------------------------------------------------------
    # STEP 5
    # FULL PAGE OCR FOR SCANNED PAGE
    # --------------------------------------------------------

    elif not is_text_sufficient(
        pdf_text
    ):

        print(
            "  No embedded image found "
            "and PDF text is insufficient."
        )

        print(
            "  Rendering complete page "
            "for GLM-OCR..."
        )

        page_image = render_page(
            page
        )

        if page_image is not None:

            ocr_text = glm_ocr_image(
                page_image,
                label=(
                    f"page {page_number}"
                )
            )

            if ocr_text:

                combined_text = merge_text_blocks(
                    combined_text,
                    ocr_text
                )

                methods.append(
                    "GLM-OCR-page"
                )

    # --------------------------------------------------------
    # STEP 6
    # Final English conversion
    # --------------------------------------------------------

    final_text = convert_to_english(
        combined_text
    )

    # --------------------------------------------------------
    # STEP 7
    # Method label
    # --------------------------------------------------------

    if not methods:

        method = "No text"

    else:

        method = "+".join(
            methods
        )

    # --------------------------------------------------------
    # STEP 8
    # Extract Bid Number from this page
    # --------------------------------------------------------

    bid_no = extract_bid_number(
        final_text
    )

    return {
        "page": page_number,
        "bid_no": bid_no,
        "method": method,
        "text": final_text,
        "image_count": len(images)
    }


# ============================================================
# PROCESS COMPLETE PDF
# ============================================================

def process_pdf(
    pdf_path: str
) -> dict:
    """
    Process complete PDF page by page.

    IMPORTANT:
        This function returns extraction data in memory.

        It does NOT save JSON.
    """

    pdf_path = Path(
        pdf_path
    )

    # --------------------------------------------------------
    # Validate file
    # --------------------------------------------------------

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF file not found: "
            f"{pdf_path}"
        )

    if not pdf_path.is_file():

        raise FileNotFoundError(
            f"Input path is not a file: "
            f"{pdf_path}"
        )

    if (
        pdf_path.suffix.lower()
        != ".pdf"
    ):

        raise ValueError(
            "Input file must have "
            "a .pdf extension."
        )

    # --------------------------------------------------------
    # Open PDF
    # --------------------------------------------------------

    try:

        document = fitz.open(
            str(pdf_path)
        )

    except Exception as error:

        raise RuntimeError(
            f"Could not open PDF: "
            f"{error}"
        )

    if document.page_count == 0:

        document.close()

        raise RuntimeError(
            "PDF contains no pages."
        )

    pages = []

    try:

        # ----------------------------------------------------
        # Process pages
        # ----------------------------------------------------

        for page_index in range(
            document.page_count
        ):

            page_number = (
                page_index + 1
            )

            try:

                page = document[
                    page_index
                ]

                page_result = process_page(
                    document,
                    page,
                    page_number
                )

                pages.append(
                    page_result
                )

            except KeyboardInterrupt:

                print(
                    "\nExtraction stopped "
                    "by user."
                )

                raise

            except Exception as error:

                print(
                    f"[WARNING] "
                    f"Could not process page "
                    f"{page_number}: "
                    f"{error}"
                )

                pages.append(
                    {
                        "page": page_number,
                        "bid_no": "",
                        "method": "error",
                        "text": "",
                        "image_count": 0
                    }
                )

        # ----------------------------------------------------
        # PROPAGATE BID NUMBER
        # ----------------------------------------------------

        current_bid_no = ""

        for page_result in pages:

            detected_bid = (
                page_result.get(
                    "bid_no",
                    ""
                )
                if isinstance(
                    page_result,
                    dict
                )
                else ""
            )

            if detected_bid:

                current_bid_no = detected_bid

            if isinstance(
                page_result,
                dict
            ):

                page_result[
                    "bid_no"
                ] = current_bid_no

    finally:

        document.close()

    return {
        "document": pdf_path.name,
        "pages": pages
    }


# ============================================================
# SAVE TXT
# ============================================================

def save_text(
    data: dict,
    output_path: str
):
    """
    Save page-wise extracted text.

    This is the ONLY output file created by this script.

    No JSON is created.
    """

    output_path = Path(
        output_path
    )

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
                f"Document: "
                f"{data['document']}\n"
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
                    f"METHOD: "
                    f"{page['method']}\n"
                )

                file.write(
                    f"IMAGES: "
                    f"{page['image_count']}\n"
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
            f"Could not save TXT: "
            f"{error}"
        )

    print(
        f"TXT saved: {output_path}"
    )


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Extract tender PDF text using "
            "PyMuPDF + GLM-OCR and save "
            "English-only TXT."
        )
    )

    # --------------------------------------------------------
    # INPUT PDF
    # --------------------------------------------------------

    parser.add_argument(
        "--input",
        required=True,
        help="Input PDF path"
    )

    # --------------------------------------------------------
    # TXT OUTPUT
    # --------------------------------------------------------

    parser.add_argument(
        "--text-output",
        default=None,
        help=(
            "English extracted TXT output path"
        )
    )

    args = parser.parse_args()

    # ========================================================
    # START
    # ========================================================

    print()
    print("=" * 70)
    print("TENDER DOCUMENT PDF EXTRACTION")
    print("=" * 70)

    print(
        f"Input PDF : {args.input}"
    )

    print(
        "PDF Text  : PyMuPDF"
    )

    print(
        f"Image OCR : {MODEL_NAME}"
    )

    print(
        "Translation: Hindi -> English"
    )

    print(
        "Output    : TXT ONLY"
    )

    print(
        "JSON      : NOT GENERATED"
    )

    print("=" * 70)

    try:

        # ----------------------------------------------------
        # Input
        # ----------------------------------------------------

        input_path = Path(
            args.input
        )

        # ----------------------------------------------------
        # TXT output
        # ----------------------------------------------------

        if args.text_output:

            text_output = Path(
                args.text_output
            )

        else:

            text_output = (
                Path("data/metadata")
                / "combined_extracted.txt"
            )

        # ----------------------------------------------------
        # Extract PDF
        # ----------------------------------------------------

        extracted_data = process_pdf(
            args.input
        )

        # ----------------------------------------------------
        # Save ONLY TXT
        # ----------------------------------------------------

        save_text(
            extracted_data,
            text_output
        )

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        total_pages = len(
            extracted_data["pages"]
        )

        image_pages = sum(
            1
            for page
            in extracted_data["pages"]
            if page["image_count"] > 0
        )

        total_images = sum(
            page["image_count"]
            for page
            in extracted_data["pages"]
        )

        # ----------------------------------------------------
        # Finished
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("PDF EXTRACTION COMPLETED")
        print("=" * 70)

        print(
            f"Pages processed : {total_pages}"
        )

        print(
            f"Pages with images: {image_pages}"
        )

        print(
            f"Total images    : {total_images}"
        )

        print(
            f"English TXT     : {text_output}"
        )

        print(
            "JSON generated  : NO"
        )

        print("=" * 70)

    except KeyboardInterrupt:

        print(
            "\n[STOPPED] "
            "Extraction interrupted by user."
        )

    except FileNotFoundError as error:

        print(
            f"\n[ERROR] {error}"
        )

    except ValueError as error:

        print(
            f"\n[ERROR] {error}"
        )

    except RuntimeError as error:

        print(
            f"\n[ERROR] {error}"
        )

    except Exception as error:

        print(
            f"\n[UNEXPECTED ERROR] {error}"
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()