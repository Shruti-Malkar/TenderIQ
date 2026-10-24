import json
import re
from pathlib import Path
from datetime import datetime

import fitz  # PyMuPDF

try:
    import pdfplumber
except ImportError:
    pdfplumber = None


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Downloaded specification PDFs
SPECIFICATIONS_DIR = PROJECT_ROOT / "data" / "specifications"

# Extracted text and structured output
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "specifications"


def _clean_text(value: str) -> str:
    """Normalize whitespace without removing meaningful line breaks."""
    value = value.replace("\x00", "")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _extract_text_and_layout(pdf_path: Path) -> dict:
    """
    Extract page text and basic layout elements using PyMuPDF.

    The output keeps the original page text as a fallback, while also adding
    generic blocks (paragraphs/headings when detectable) and tables when
    pdfplumber is installed and can detect them.
    """
    page_results = []
    full_text = []

    try:
        with fitz.open(pdf_path) as document:
            for page_number, page in enumerate(document, start=1):
                page_text = _clean_text(page.get_text("text", sort=True))

                # Capture positioned text blocks and font-size hints.
                raw_dict = page.get_text("dict", sort=True)
                page_blocks = []
                font_sizes = []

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
                                block_sizes.append(float(span.get("size", 0) or 0))
                                font_sizes.append(float(span.get("size", 0) or 0))

                    block_text = _clean_text("\n".join(lines))
                    if not block_text:
                        continue

                    avg_size = sum(block_sizes) / len(block_sizes) if block_sizes else 0
                    page_blocks.append({
                        "type": "text_block",
                        "text": block_text,
                        "bbox": [round(float(v), 2) for v in block.get("bbox", [])],
                        "font_size": round(avg_size, 2),
                    })

                # Conservative heading heuristic: larger-than-page-median,
                # short text blocks, not a replacement for a layout parser.
                median_size = 0
                if font_sizes:
                    sorted_sizes = sorted(font_sizes)
                    median_size = sorted_sizes[len(sorted_sizes) // 2]

                for block in page_blocks:
                    lines = [line.strip() for line in block["text"].splitlines() if line.strip()]
                    is_heading = (
                        bool(lines)
                        and len(block["text"]) <= 140
                        and len(lines) <= 3
                        and median_size > 0
                        and block["font_size"] >= median_size * 1.12
                    )
                    if is_heading:
                        block["type"] = "possible_heading"

                # Attempt table extraction. Keep it optional so the script
                # still runs when pdfplumber is not installed.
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
                                    # Use first row as headers when it is usable.
                                    headers = rows[0]
                                    data_rows = rows[1:] if len(rows) > 1 else []
                                    tables.append({
                                        "table_number": table_index,
                                        "headers": headers,
                                        "rows": data_rows,
                                        "raw_rows": rows,
                                    })
                    except Exception:
                        # A table-detection failure must not prevent text extraction.
                        tables = []

                page_results.append({
                    "page_number": page_number,
                    "text": page_text,
                    "blocks": page_blocks,
                    "tables": tables,
                })

                full_text.append(f"\n--- Page {page_number} ---\n{page_text}")

        extracted_text = "\n".join(full_text).strip()
        return {
            "success": True,
            "file_name": pdf_path.name,
            "total_pages": len(page_results),
            "character_count": len(extracted_text),
            "needs_ocr": len(extracted_text) < 100,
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

    processed_count = 0
    failed_count = 0
    ocr_candidates = []
    tables_found = 0
    possible_headings_found = 0

    for pdf_path in pdf_files:
        # Preserve the bid-number folder structure.
        relative_path = pdf_path.relative_to(SPECIFICATIONS_DIR)
        output_folder = OUTPUT_DIR / relative_path.parent
        output_folder.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing: {relative_path}")
        result = extract_text_from_pdf(pdf_path)

        if not result["success"]:
            failed_count += 1
            print("Extraction failed:", result["error"])
            continue

        # Save plain text for the existing direct-response feature.
        text_path = output_folder / f"{pdf_path.stem}.txt"
        text_path.write_text(result["text"], encoding="utf-8")

        # Save metadata plus layout information. Existing fields are retained.
        metadata = {
            "source_file": str(relative_path),
            "total_pages": result["total_pages"],
            "character_count": result["character_count"],
            "needs_ocr": result["needs_ocr"],
            "extracted_at": datetime.now().isoformat(timespec="seconds"),
            "extraction_method": "PyMuPDF text/layout blocks"
                + (" + pdfplumber table detection" if pdfplumber else ""),
            "structure_notes": [
                "Page text is retained as a fallback.",
                "Blocks and possible headings are heuristic detections, not guaranteed semantic labels.",
                "Tables are included only when detected by pdfplumber.",
                "If a table is missing or malformed, consult the original PDF; scanned PDFs may need OCR.",
            ],
            "pages": result["pages"],
        }

        metadata_path = output_folder / f"{pdf_path.stem}.json"
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        processed_count += 1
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
        print("Tables detected:", tables_count_for_file)
        print("Possible headings detected:", headings_count_for_file)
        print("Text saved:", text_path)
        print("Structured metadata saved:", metadata_path)

        if result["needs_ocr"]:
            ocr_candidates.append(str(relative_path))
            print("WARNING: Very little text found. This PDF may require OCR.")

    print("\n" + "=" * 50)
    print("SPECIFICATION EXTRACTION SUMMARY")
    print("=" * 50)
    print("PDFs found:", len(pdf_files))
    print("Successfully processed:", processed_count)
    print("Failed:", failed_count)
    print("Tables detected:", tables_found)
    print("Possible headings detected:", possible_headings_found)
    print("Possible OCR candidates:", len(ocr_candidates))

    if ocr_candidates:
        print("\nPDFs to check for OCR:")
        for filename in ocr_candidates:
            print("-", filename)


if __name__ == "__main__":
    process_specifications()
