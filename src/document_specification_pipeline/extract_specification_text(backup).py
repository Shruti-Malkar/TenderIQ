import json
import re
from pathlib import Path
from datetime import datetime

import fitz  # PyMuPDF

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import pytesseract
    from PIL import Image, ImageEnhance, ImageOps
    import io
except ImportError:
    pytesseract = None
    Image = None
    ImageEnhance = None
    ImageOps = None
    io = None


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Downloaded specification PDFs
SPECIFICATIONS_DIR = PROJECT_ROOT / "data" / "specifications"

# Extracted text and structured output
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "specifications"

# OCR settings. Higher DPI improves recognition on scanned/photographed pages.
OCR_DPI = 300
OCR_LANGUAGE = "eng"
OCR_CONFIG = "--oem 3 --psm 3"


def _clean_text(value: str) -> str:
    """Normalize whitespace without removing meaningful line breaks."""
    value = (value or "").replace("\x00", "")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n[ \t]+", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _text_looks_useful(text: str) -> bool:
    """Return False when a page appears to contain only a scan/image, not text."""
    text = _clean_text(text)
    alphanumeric_count = sum(char.isalnum() for char in text)
    # A page that only extracts a page number (e.g. '1') should trigger OCR.
    return len(text) >= 40 and alphanumeric_count >= 25


def _ocr_page(page) -> str:
    """Render a PDF page and OCR it with Tesseract, returning readable text."""
    if pytesseract is None or Image is None:
        raise RuntimeError(
            "OCR dependencies are missing. Install them with: "
            "pip install pytesseract Pillow, and install the Tesseract OCR application."
        )

    # Render the scanned page at a higher resolution than the default 72 DPI.
    pix = page.get_pixmap(matrix=fitz.Matrix(OCR_DPI / 72, OCR_DPI / 72), alpha=False)
    image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")

    # Improve contrast on photographed/scanned pages without aggressive thresholding.
    image = ImageOps.autocontrast(image)
    image = ImageEnhance.Contrast(image).enhance(1.5)
    image = ImageEnhance.Sharpness(image).enhance(1.4)

    text = pytesseract.image_to_string(
        image,
        lang=OCR_LANGUAGE,
        config=OCR_CONFIG,
    )
    return _clean_text(text)


def _extract_ocr_blocks(text: str) -> list:
    """Represent OCR text as blocks so downstream JSON keeps a consistent shape."""
    blocks = []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    for paragraph in paragraphs:
        blocks.append({
            "type": "ocr_text_block",
            "text": paragraph,
            "bbox": [],
            "font_size": 0,
        })
    return blocks


def _extract_text_and_layout(pdf_path: Path) -> dict:
    """Extract native PDF text, and automatically OCR pages with little/no text."""
    page_results = []
    full_text = []
    ocr_pages = []
    ocr_errors = []

    try:
        with fitz.open(pdf_path) as document:
            for page_number, page in enumerate(document, start=1):
                native_text = _clean_text(page.get_text("text", sort=True))
                page_text = native_text
                used_ocr = False
                ocr_error = None

                # OCR is performed page-by-page. This also handles mixed PDFs where
                # some pages contain selectable text and other pages are scanned.
                if not _text_looks_useful(native_text):
                    try:
                        ocr_text = _ocr_page(page)
                        if _text_looks_useful(ocr_text):
                            page_text = ocr_text
                            used_ocr = True
                            ocr_pages.append(page_number)
                        else:
                            # Keep whichever version contains more useful text.
                            if len(ocr_text) > len(native_text):
                                page_text = ocr_text
                            ocr_error = "OCR completed but produced very little readable text."
                    except Exception as exc:
                        ocr_error = str(exc)
                        ocr_errors.append({"page_number": page_number, "error": ocr_error})

                # Native layout blocks are useful for digitally generated PDFs.
                page_blocks = []
                font_sizes = []
                if not used_ocr:
                    raw_dict = page.get_text("dict", sort=True)
                    for block in raw_dict.get("blocks", []):
                        if block.get("type") != 0:
                            continue

                        lines = []
                        block_sizes = []
                        for line in block.get("lines", []):
                            spans = line.get("spans", [])
                            line_text = "".join(span.get("text", "") for span in spans).strip()
                            if line_text:
                                lines.append(line_text)
                            for span in spans:
                                if span.get("text", "").strip():
                                    size = float(span.get("size", 0) or 0)
                                    block_sizes.append(size)
                                    font_sizes.append(size)

                        block_text = _clean_text("\n".join(lines))
                        if block_text:
                            avg_size = sum(block_sizes) / len(block_sizes) if block_sizes else 0
                            page_blocks.append({
                                "type": "text_block",
                                "text": block_text,
                                "bbox": [round(float(v), 2) for v in block.get("bbox", [])],
                                "font_size": round(avg_size, 2),
                            })

                    # Conservative heading heuristic for native text blocks.
                    median_size = 0
                    if font_sizes:
                        sorted_sizes = sorted(font_sizes)
                        median_size = sorted_sizes[len(sorted_sizes) // 2]

                    for block in page_blocks:
                        lines = [line.strip() for line in block["text"].splitlines() if line.strip()]
                        if (
                            lines
                            and len(block["text"]) <= 140
                            and len(lines) <= 3
                            and median_size > 0
                            and block["font_size"] >= median_size * 1.12
                        ):
                            block["type"] = "possible_heading"
                else:
                    page_blocks = _extract_ocr_blocks(page_text)

                # Table extraction is optional. It is most effective on digital PDFs;
                # OCR text remains available even when tables cannot be reconstructed.
                tables = []
                if pdfplumber is not None:
                    try:
                        with pdfplumber.open(pdf_path) as plumber_pdf:
                            plumber_page = plumber_pdf.pages[page_number - 1]
                            extracted_tables = plumber_page.extract_tables() or []
                            for table_index, table in enumerate(extracted_tables, start=1):
                                rows = []
                                for row in table:
                                    if row is None:
                                        continue
                                    cleaned_row = [
                                        _clean_text(str(cell)) if cell is not None else ""
                                        for cell in row
                                    ]
                                    if any(cleaned_row):
                                        rows.append(cleaned_row)
                                if rows:
                                    tables.append({
                                        "table_number": table_index,
                                        "headers": rows[0],
                                        "rows": rows[1:] if len(rows) > 1 else [],
                                        "raw_rows": rows,
                                    })
                    except Exception:
                        tables = []

                page_results.append({
                    "page_number": page_number,
                    "text": page_text,
                    "text_extraction_method": "OCR (Tesseract)" if used_ocr else "PyMuPDF",
                    "ocr_used": used_ocr,
                    "ocr_error": ocr_error,
                    "blocks": page_blocks,
                    "tables": tables,
                })
                full_text.append(f"\n--- Page {page_number} ---\n{page_text}")

        extracted_text = "\n".join(full_text).strip()
        needs_ocr = any(
            not _text_looks_useful(page_result["text"])
            for page_result in page_results
        )
        return {
            "success": True,
            "file_name": pdf_path.name,
            "total_pages": len(page_results),
            "character_count": len(extracted_text),
            "needs_ocr": needs_ocr,
            "ocr_used": bool(ocr_pages),
            "ocr_pages": ocr_pages,
            "ocr_errors": ocr_errors,
            "text": extracted_text,
            "pages": page_results,
            "error": None,
        }

    except Exception as exc:
        return {
            "success": False,
            "file_name": pdf_path.name,
            "total_pages": 0,
            "character_count": 0,
            "needs_ocr": True,
            "ocr_used": False,
            "ocr_pages": [],
            "ocr_errors": ocr_errors,
            "text": "",
            "pages": [],
            "error": str(exc),
        }


def extract_text_from_pdf(pdf_path: Path) -> dict:
    """Compatibility wrapper retained for existing imports/callers."""
    return _extract_text_and_layout(pdf_path)


def process_specifications():
    """Process downloaded specification PDFs, grouped by bid number."""
    if not SPECIFICATIONS_DIR.exists():
        print("Specification directory not found:", SPECIFICATIONS_DIR)
        return

    pdf_files = list(SPECIFICATIONS_DIR.rglob("*.pdf"))
    if not pdf_files:
        print("No specification PDFs found.")
        return

    print(f"Found {len(pdf_files)} specification PDF(s).")
    print("Table extraction:", "enabled (pdfplumber)" if pdfplumber else
          "unavailable (install pdfplumber for table detection)")
    print("OCR:", "enabled (Tesseract)" if pytesseract else
          "unavailable (install pytesseract, Pillow, and Tesseract OCR)")

    processed_count = 0
    failed_count = 0
    ocr_candidates = []
    ocr_processed_count = 0
    tables_found = 0
    possible_headings_found = 0

    for pdf_path in pdf_files:
        relative_path = pdf_path.relative_to(SPECIFICATIONS_DIR)
        output_folder = OUTPUT_DIR / relative_path.parent
        output_folder.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing: {relative_path}")
        result = extract_text_from_pdf(pdf_path)

        if not result["success"]:
            failed_count += 1
            print("Extraction failed:", result["error"])
            continue

        # Save plain text for the existing specification-answering feature.
        text_path = output_folder / f"{pdf_path.stem}.txt"
        text_path.write_text(result["text"], encoding="utf-8")

        extraction_methods = sorted({
            page.get("text_extraction_method", "PyMuPDF")
            for page in result["pages"]
        })
        metadata = {
            "source_file": str(relative_path),
            "total_pages": result["total_pages"],
            "character_count": result["character_count"],
            "needs_ocr": result["needs_ocr"],
            "ocr_used": result["ocr_used"],
            "ocr_pages": result["ocr_pages"],
            "ocr_errors": result["ocr_errors"],
            "extracted_at": datetime.now().isoformat(timespec="seconds"),
            "extraction_method": " + ".join(extraction_methods)
                + (" + pdfplumber table detection" if pdfplumber else ""),
            "structure_notes": [
                "Pages with little or no selectable text are rendered at 300 DPI and OCR-processed with Tesseract.",
                "OCR text may contain recognition mistakes, especially in faint, skewed, or low-resolution scans.",
                "Blocks and possible headings are heuristic detections, not guaranteed semantic labels.",
                "Tables are included only when detected by pdfplumber; OCR text is not automatically reconstructed into table cells.",
            ],
            "pages": result["pages"],
        }
        metadata_path = output_folder / f"{pdf_path.stem}.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        processed_count += 1
        if result["ocr_used"]:
            ocr_processed_count += 1
        tables_count_for_file = sum(len(page.get("tables", [])) for page in result["pages"])
        headings_count_for_file = sum(
            1 for page in result["pages"]
            for block in page.get("blocks", [])
            if block.get("type") == "possible_heading"
        )
        tables_found += tables_count_for_file
        possible_headings_found += headings_count_for_file

        print("Pages:", result["total_pages"])
        print("Characters:", result["character_count"])
        print("OCR used:", result["ocr_used"], "| OCR pages:", result["ocr_pages"])
        print("Tables detected:", tables_count_for_file)
        print("Possible headings detected:", headings_count_for_file)
        print("Text saved:", text_path)
        print("Structured metadata saved:", metadata_path)

        if result["needs_ocr"]:
            ocr_candidates.append(str(relative_path))
            print("WARNING: One or more pages still have very little readable text after OCR.")
        if result["ocr_errors"]:
            for error in result["ocr_errors"]:
                print(f"OCR warning on page {error['page_number']}: {error['error']}")

    print("\n" + "=" * 50)
    print("SPECIFICATION EXTRACTION SUMMARY")
    print("=" * 50)
    print("PDFs found:", len(pdf_files))
    print("Successfully processed:", processed_count)
    print("Failed:", failed_count)
    print("PDFs where OCR was used:", ocr_processed_count)
    print("Tables detected:", tables_found)
    print("Possible headings detected:", possible_headings_found)
    print("PDFs still needing OCR/review:", len(ocr_candidates))

    if ocr_candidates:
        print("\nPDFs to check:")
        for filename in ocr_candidates:
            print("-", filename)


if __name__ == "__main__":
    process_specifications()
