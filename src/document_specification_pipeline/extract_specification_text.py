import json
import re
import tempfile
from pathlib import Path
from datetime import datetime

import fitz  # PyMuPDF
import io
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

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

# GLM-OCR settings. The model is downloaded from Hugging Face on first use.
MODEL_NAME = "zai-org/GLM-OCR"
OCR_DPI = 300
MAX_NEW_TOKENS = 2048
OCR_PROMPT = "Text Recognition:"

# Load the model only once, then reuse it for all scanned pages.
_glm_processor = None
_glm_model = None


def _load_glm_ocr():
    global _glm_processor, _glm_model
    if _glm_processor is not None and _glm_model is not None:
        return _glm_processor, _glm_model

    print("\nLoading GLM-OCR model (first use may take a while)...")
    print("Model:", MODEL_NAME)
    try:
        _glm_processor = AutoProcessor.from_pretrained(MODEL_NAME)
        _glm_model = AutoModelForImageTextToText.from_pretrained(
            MODEL_NAME,
            torch_dtype="auto",
            device_map="auto",
        )
        print("GLM-OCR loaded successfully.")
    except Exception as exc:
        _glm_processor = None
        _glm_model = None
        raise RuntimeError(
            "Could not load GLM-OCR. Check internet access, installed libraries, "
            "and whether your computer has enough memory. Original error: " + str(exc)
        ) from exc
    return _glm_processor, _glm_model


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
    """Render one PDF page and extract its text using the local GLM-OCR model."""
    processor, model = _load_glm_ocr()

    # Render scanned page at 300 DPI for better recognition.
    pix = page.get_pixmap(
        matrix=fitz.Matrix(OCR_DPI / 72, OCR_DPI / 72),
        alpha=False,
    )
    image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

    # Save the rendered page to a stable temporary file. GLM-OCR's processor
    # accepts a local image path in the image URL field.
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            temp_path = temp_file.name
        image.save(temp_path, format="PNG")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "url": str(Path(temp_path).resolve())},
                {"type": "text", "text": OCR_PROMPT},
            ],
        }]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        # Device-map auto may place layers on CPU/disk, but inputs should be
        # moved to the device of the model's input embedding layer.
        try:
            input_device = model.get_input_embeddings().weight.device
            if input_device.type == "meta":
                input_device = model.device
        except Exception:
            input_device = model.device
        inputs = inputs.to(input_device)

        # Some Transformers/model versions may return token_type_ids that this
        # model does not accept.
        inputs.pop("token_type_ids", None)

        print(f"    Running GLM-OCR inference for rendered page ({image.width}x{image.height})...")
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)

        # Only decode newly generated tokens, not the prompt tokens.
        input_length = inputs["input_ids"].shape[-1]
        output_ids = generated_ids[0][input_length:]
        output_text = processor.decode(output_ids, skip_special_tokens=True)
        output_text = _clean_text(output_text)
        print(f"    GLM-OCR returned {len(output_text)} characters.")
        return output_text
    finally:
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink(missing_ok=True)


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
                        if ocr_text:
                            # Use OCR output when it is non-empty, even if the
                            # page is sparse. needs_ocr is calculated separately.
                            page_text = ocr_text
                            used_ocr = True
                            ocr_pages.append(page_number)
                            if not _text_looks_useful(ocr_text):
                                ocr_error = "GLM-OCR ran but returned very little readable text."
                        else:
                            ocr_error = "GLM-OCR ran but returned empty text."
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
                    "text_extraction_method": "OCR (GLM-OCR)" if used_ocr else "PyMuPDF",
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
    print("Running script:", Path(__file__).resolve())
    print("Project root:", PROJECT_ROOT)
    print("Input directory:", SPECIFICATIONS_DIR)
    print("Output directory:", OUTPUT_DIR)
    print("Table extraction:", "enabled (pdfplumber)" if pdfplumber else
          "unavailable (install pdfplumber for table detection)")
    print("OCR engine: GLM-OCR (local Hugging Face model; no Tesseract dependency)")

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
                "Pages with little or no selectable text are rendered at 300 DPI and OCR-processed with the local GLM-OCR model.",
                "Tesseract is not used; GLM-OCR runs locally through Hugging Face Transformers.",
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
