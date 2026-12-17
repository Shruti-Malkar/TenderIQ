"""
Robust Docling layout extraction for tender PDFs.

Key fixes:
1. Tables are explicitly extracted into row-level elements.
2. Table cells are preserved as structured text: "FIELD | VALUE".
3. Page/bbox provenance is preserved.
4. OCR is configurable instead of being forced on/off.
5. GPU is configurable; CUDA is not hard-coded.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from docling_core.types.doc import ContentLayer

from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.document_converter import PdfFormatOption
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline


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

INPUT_FILE = ROOT_DIR / "data" / "combined" / "combined_tender.pdf"
OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "layout"

DOCUMENT_JSON = OUTPUT_DIR / "docling_document.json"
MARKDOWN_FILE = OUTPUT_DIR / "document.md"
LAYOUT_FILE = OUTPUT_DIR / "layout_elements.json"

# For this tender PDF, native PDF text is already available.
# Set TENDER_ENABLE_OCR=1 for scanned/image-only PDFs.
ENABLE_OCR = os.getenv("TENDER_ENABLE_OCR", "1") == "1"
DEDUPLICATE_EXACT_PAGES = os.getenv("TENDER_DEDUPLICATE_EXACT_PAGES", "1") == "1"
USE_CUDA = os.getenv("TENDER_USE_CUDA", "1") == "1"


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)
    text = text.replace("\x00", " ")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_provenance(item: Any) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []

    for prov in getattr(item, "prov", []) or []:
        page_no = getattr(prov, "page_no", None)
        bbox_obj = getattr(prov, "bbox", None)

        bbox = None
        if bbox_obj is not None:
            try:
                bbox = {
                    "l": float(bbox_obj.l),
                    "t": float(bbox_obj.t),
                    "r": float(bbox_obj.r),
                    "b": float(bbox_obj.b),
                }
            except Exception:
                bbox = None

        result.append(
            {
                "page_no": page_no,
                "bbox": bbox,
            }
        )

    return result


def table_rows(item: Any, document: Any, level: int, table_index: int) -> List[Dict]:
    """
    Convert one Docling TableItem into row-level elements.

    A row such as:
        Bid Offer Validity | 180 (Days)

    is kept together as ONE atomic element.
    """
    dataframe = None

    try:
        dataframe = item.export_to_dataframe(doc=document)
    except TypeError:
        try:
            dataframe = item.export_to_dataframe()
        except Exception:
            dataframe = None
    except Exception:
        dataframe = None

    rows: List[Dict] = []

    provenance = get_provenance(item)
    pages = [
        int(p["page_no"])
        for p in provenance
        if p.get("page_no") is not None
    ]

    page_start = min(pages) if pages else None
    page_end = max(pages) if pages else None

    first_bbox = next(
        (p.get("bbox") for p in provenance if p.get("bbox")),
        None,
    )

    if dataframe is not None and not dataframe.empty:
        for row_index, (_, row) in enumerate(dataframe.iterrows()):
            cells: List[str] = []

            for value in row.tolist():
                cell = clean_text(value)
                if not cell or cell.lower() in {"nan", "none"}:
                    continue
                cells.append(cell)

            if not cells:
                continue

            rows.append(
                {
                    "type": "table_row",
                    "level": level,
                    "text": " | ".join(cells),
                    "cells": cells,
                    "table_index": table_index,
                    "row_index": row_index,
                    "page_no": page_start,
                    "page_start": page_start,
                    "page_end": page_end,
                    "bbox": first_bbox,
                    "provenance": provenance,
                }
            )

        if rows:
            return rows

    # ------------------------------------------------------------
    # Fallback: parse Docling's Markdown table representation.
    # ------------------------------------------------------------
    try:
        markdown = item.export_to_markdown(doc=document)
    except TypeError:
        try:
            markdown = item.export_to_markdown()
        except Exception:
            markdown = ""
    except Exception:
        markdown = ""

    row_index = 0

    for line in str(markdown).splitlines():
        line = line.strip()

        if not line.startswith("|") or "|" not in line[1:]:
            continue

        cells = [
            clean_text(cell)
            for cell in line.strip("|").split("|")
        ]

        cells = [
            cell for cell in cells
            if cell and not re.fullmatch(r":?-{2,}:?", cell)
        ]

        if not cells:
            continue

        rows.append(
            {
                "type": "table_row",
                "level": level,
                "text": " | ".join(cells),
                "cells": cells,
                "table_index": table_index,
                "row_index": row_index,
                "page_no": page_start,
                "page_start": page_start,
                "page_end": page_end,
                "bbox": first_bbox,
                "provenance": provenance,
            }
        )
        row_index += 1

    return rows

def find_exact_duplicate_pages(pdf_path: Path) -> set[int]:
    """
    Detect exact duplicate PDF pages using the native text layer.

    This catches the supplied PDF's duplicate pages 96-108, which repeat
    pages 1-13. Scanned pages with no text layer are left untouched.
    """
    if not DEDUPLICATE_EXACT_PAGES:
        return set()

    try:
        import fitz
        import hashlib
    except ImportError:
        return set()

    try:
        pdf = fitz.open(str(pdf_path))
    except Exception:
        return set()

    seen = {}
    duplicates = set()

    for page_index in range(pdf.page_count):
        text = pdf[page_index].get_text("text")
        text = clean_text(text)

        if len(text) < 100:
            continue

        digest = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()

        if digest in seen:
            duplicates.add(page_index + 1)
        else:
            seen[digest] = page_index + 1

    return duplicates


def extract_layout_elements(document: Any) -> List[Dict]:
    elements: List[Dict] = []
    table_index = 0

    for item, level in document.iterate_items(
        included_content_layers={
            ContentLayer.BODY,
            ContentLayer.FURNITURE,
        }
    ):
        item_type = type(item).__name__.lower()
        label = str(getattr(item, "label", "")).lower()

        # ------------------------------------------------------------
        # TABLES: never ignore them.
        # ------------------------------------------------------------
        if "table" in item_type or label == "table":
            rows = table_rows(item, document, level, table_index)

            if rows:
                elements.extend(rows)

            table_index += 1
            continue

        text = clean_text(getattr(item, "text", ""))

        if not text:
            continue

        provenance = get_provenance(item)
        page_no = provenance[0]["page_no"] if provenance else None
        bbox = provenance[0]["bbox"] if provenance else None

        elements.append(
            {
                "type": item_type,
                "label": label,
                "level": level,
                "text": text,
                "page_no": page_no,
                "bbox": bbox,
                "provenance": provenance,
            }
        )

    return elements


def build_converter() -> DocumentConverter:
    pipeline_options = StandardPdfPipeline.get_default_options()

    # Table structure is essential for GeM bid-detail tables.
    if hasattr(pipeline_options, "do_table_structure"):
        pipeline_options.do_table_structure = True

    if hasattr(pipeline_options, "do_ocr"):
        pipeline_options.do_ocr = ENABLE_OCR

    # Prefer automatic device selection unless CUDA was explicitly requested.
    if USE_CUDA:
        try:
            import torch
            from docling.datamodel.accelerator_options import (
                AcceleratorDevice,
                AcceleratorOptions,
            )

            if torch.cuda.is_available():
                pipeline_options.accelerator_options = AcceleratorOptions(
                    device=AcceleratorDevice.CUDA
                )
        except Exception:
            # Safe fallback: Docling's default device selection.
            pass

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def main() -> None:

    import argparse

    parser = argparse.ArgumentParser(
        description="Run Docling layout detection on a tender PDF."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input PDF path"
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where layout outputs will be saved"
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    input_file = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()

    document_json = (
        output_dir / "docling_document.json"
    )

    markdown_file = (
        output_dir / "document.md"
    )

    layout_file = (
        output_dir / "layout_elements.json"
    )

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    if not input_file.exists():

        raise FileNotFoundError(
            f"PDF not found: {input_file}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Start
    # --------------------------------------------------------

    print("=" * 80)
    print("ROBUST DOCLING LAYOUT DETECTION")
    print("=" * 80)

    print("Input :", input_file)
    print("Output:", output_dir)
    print("OCR   :", ENABLE_OCR)
    print("CUDA  :", USE_CUDA)
    print("Dedup :", DEDUPLICATE_EXACT_PAGES)

    # --------------------------------------------------------
    # Build converter
    # --------------------------------------------------------

    converter = build_converter()

    # --------------------------------------------------------
    # Convert PDF
    # --------------------------------------------------------

    result = converter.convert(
        input_file
    )

    document = result.document

    print("PDF conversion completed.")

    # --------------------------------------------------------
    # Save Docling document
    # --------------------------------------------------------

    save_json(
        document_json,
        document.export_to_dict()
    )

    # --------------------------------------------------------
    # Save Markdown
    # --------------------------------------------------------

    markdown_file.write_text(
        document.export_to_markdown(),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Extract layout elements
    # --------------------------------------------------------

    elements = extract_layout_elements(
        document
    )

    # --------------------------------------------------------
    # Remove exact duplicate pages
    # --------------------------------------------------------

    duplicate_pages = (
        find_exact_duplicate_pages(
            input_file
        )
    )

    if duplicate_pages:

        elements = [
            element
            for element in elements
            if element.get("page_no")
            not in duplicate_pages
        ]

    # --------------------------------------------------------
    # Save layout elements
    # --------------------------------------------------------

    save_json(
        layout_file,
        {
            "pipeline_stage":
                "layout_detection",

            "table_rows_preserved":
                True,

            "ocr_enabled":
                ENABLE_OCR,

            "exact_duplicate_pages_removed":
                sorted(
                    duplicate_pages
                ),

            "element_count":
                len(elements),

            "elements":
                elements,
        },
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    table_rows_count = sum(
        1
        for element in elements
        if element.get("type") == "table_row"
    )

    text_count = sum(
        1
        for element in elements
        if element.get("type") == "text"
    )

    print()
    print("=" * 80)
    print("LAYOUT DETECTION COMPLETED")
    print("=" * 80)

    print(
        f"Total elements : {len(elements)}"
    )

    print(
        f"Text elements  : {text_count}"
    )

    print(
        f"Table rows     : {table_rows_count}"
    )

    print(
        f"Duplicate pages: {len(duplicate_pages)}"
    )

    print(
        f"Layout JSON    : {layout_file}"
    )

    print(
        f"Markdown       : {markdown_file}"
    )

    print("=" * 80)

if __name__ == "__main__":
    main()
