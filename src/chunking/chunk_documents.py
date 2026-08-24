import json
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "sections"
    / "sections.json"
)

METADATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "metadata"
    / "tender_metadata.json"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "chunks"
)

OUTPUT_FILE = OUTPUT_DIR / "chunks.json"


# ============================================================
# CHUNK CONFIGURATION
# ============================================================

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


# ============================================================
# LOAD JSON
# ============================================================

def load_json(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found:\n{file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# SAVE JSON
# ============================================================

def save_json(file_path, data):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )


# ============================================================
# NORMALIZE METADATA
# ============================================================

def build_metadata_index(metadata_data):

    index = {}

    # --------------------------------------------------------
    # Case 1:
    # {
    #     "tenders": [...]
    # }
    # --------------------------------------------------------

    if isinstance(metadata_data, dict):

        tenders = metadata_data.get(
            "tenders",
            []
        )

        if isinstance(tenders, list):

            for tender in tenders:

                if not isinstance(tender, dict):
                    continue

                tender_id = tender.get(
                    "tender_id"
                )

                bid_number = tender.get(
                    "bid_number"
                )

                if tender_id:
                    index[tender_id] = tender

                if bid_number:
                    index[bid_number] = tender

        # ----------------------------------------------------
        # Case 2:
        # metadata keyed directly by tender_id
        # ----------------------------------------------------

        for key, value in metadata_data.items():

            if isinstance(value, dict):

                if key.startswith("tender_"):

                    index[key] = value

    # --------------------------------------------------------
    # Case 3:
    # metadata is a list
    # --------------------------------------------------------

    elif isinstance(metadata_data, list):

        for tender in metadata_data:

            if not isinstance(tender, dict):
                continue

            tender_id = tender.get(
                "tender_id"
            )

            bid_number = tender.get(
                "bid_number"
            )

            if tender_id:
                index[tender_id] = tender

            if bid_number:
                index[bid_number] = tender

    return index


# ============================================================
# CLEAN TEXT
# ============================================================

def clean_text(text):

    if text is None:
        return ""

    text = str(text)

    text = text.replace(
        "\r",
        " "
    )

    text = text.replace(
        "\n",
        " "
    )

    text = " ".join(
        text.split()
    )

    return text.strip()


# ============================================================
# GET SECTION TITLE
# ============================================================

def get_section_title(section):

    """
    Extract section title from the actual sections.json
    structure.

    Supported keys:
        title
        section_title
        name
    """

    if not isinstance(section, dict):
        return ""

    title = (
        section.get("title")
        or section.get("section_title")
        or section.get("name")
        or ""
    )

    return clean_text(title)


# ============================================================
# GET SUBSECTION TITLE
# ============================================================

def get_subsection_title(subsection):

    """
    Extract subsection title.

    Supported keys:
        subsection_title
        title
        name
    """

    if not isinstance(subsection, dict):
        return ""

    title = (
        subsection.get("subsection_title")
        or subsection.get("title")
        or subsection.get("name")
        or ""
    )

    return clean_text(title)


# ============================================================
# WORD CHUNKING
# ============================================================

def create_word_chunks(
    words,
    chunk_size,
    overlap
):

    if not words:
        return []

    if overlap >= chunk_size:

        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
        )

    step = chunk_size - overlap

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk_words = words[
            start:end
        ]

        if chunk_words:

            chunks.append(
                chunk_words
            )

        if end >= len(words):
            break

        start += step

    return chunks


# ============================================================
# GET PAGE RANGE
# ============================================================

def get_page_range(items):

    pages = []

    for item in items:

        page_no = item.get(
            "page_no"
        )

        if isinstance(
            page_no,
            int
        ):

            pages.append(
                page_no
            )

    if not pages:

        return None, None

    return (
        min(pages),
        max(pages)
    )


# ============================================================
# EXTRACT CONTENT ITEMS
# ============================================================

def extract_content_items(
    content
):

    result = []

    if not isinstance(
        content,
        list
    ):

        return result

    for item in content:

        if not isinstance(
            item,
            dict
        ):

            continue

        text = clean_text(
            item.get(
                "text",
                ""
            )
        )

        if not text:
            continue

        result.append(
            {
                "text": text,
                "page_no": item.get(
                    "page_no"
                )
            }
        )

    return result


# ============================================================
# BUILD SECTION UNITS
# ============================================================

def build_section_units(
    section
):

    units = []

    section_id = section.get(
        "section_id"
    )

    # --------------------------------------------------------
    # DIRECT SECTION CONTENT
    # --------------------------------------------------------

    direct_content = extract_content_items(
        section.get(
            "content",
            []
        )
    )

    if direct_content:

        units.append(
            {
                "subsection_id": None,
                "subsection_title": None,
                "content": direct_content,
                "order": 0,
                "first_page": (
                    get_page_range(
                        direct_content
                    )[0]
                    if get_page_range(
                        direct_content
                    )[0] is not None
                    else 999999
                )
            }
        )

    # --------------------------------------------------------
    # SUBSECTIONS
    # --------------------------------------------------------

    subsections = section.get(
        "subsections",
        []
    )

    if not isinstance(
        subsections,
        list
    ):

        subsections = []

    for index, subsection in enumerate(
        subsections,
        start=1
    ):

        if not isinstance(
            subsection,
            dict
        ):

            continue

        subsection_id = (
            subsection.get(
                "subsection_id"
            )
            or
            subsection.get(
                "id"
            )
        )

        subsection_title = get_subsection_title(
            subsection
        )

        # ----------------------------------------------------
        # If detector did not create subsection_id,
        # create a stable one.
        # ----------------------------------------------------

        if not subsection_id:

            subsection_id = (
                f"{section_id}"
                f"_subsection_"
                f"{index:03d}"
            )

        subsection_content = extract_content_items(
            subsection.get(
                "content",
                []
            )
        )

        # ----------------------------------------------------
        # Some detector versions may store heading separately.
        # ----------------------------------------------------

        heading_text = clean_text(
            subsection.get(
                "text",
                ""
            )
        )

        if heading_text:

            heading_page = subsection.get(
                "page_no"
            )

            heading_item = {
                "text": heading_text,
                "page_no": heading_page
            }

            subsection_content.insert(
                0,
                heading_item
            )

        if not subsection_content:
            continue

        first_page, _ = get_page_range(
            subsection_content
        )

        units.append(
            {
                "subsection_id": subsection_id,
                "subsection_title": subsection_title,
                "content": subsection_content,
                "order": index,
                "first_page": (
                    first_page
                    if first_page is not None
                    else 999999
                )
            }
        )

    # --------------------------------------------------------
    # Sort units by page.
    # --------------------------------------------------------

    units.sort(
        key=lambda x: (
            x.get(
                "first_page",
                0
            ),
            x.get(
                "order",
                0
            )
        )
    )

    return units


# ============================================================
# CREATE CHUNKS
# ============================================================

def create_chunks(
    sections_data,
    metadata_index
):

    final_chunks = []

    vector_counter = 0

    tenders = sections_data.get(
        "tenders",
        []
    )

    if not isinstance(tenders, list):

        raise ValueError(
            "'tenders' must be a list in sections.json."
        )

    for tender in tenders:

        if not isinstance(tender, dict):
            continue

        tender_id = tender.get(
            "tender_id"
        )

        bid_number = tender.get(
            "bid_number"
        )

        tender_metadata = (
            metadata_index.get(
                tender_id
            )
            or
            metadata_index.get(
                bid_number
            )
            or {}
        )

        sections = tender.get(
            "sections",
            []
        )

        if not isinstance(
            sections,
            list
        ):

            continue

        for section in sections:

            if not isinstance(
                section,
                dict
            ):

                continue

            section_id = section.get(
                "section_id"
            )

            # =================================================
            # IMPORTANT FIX
            # =================================================
            # Your sections.json uses "title".
            # We now correctly support:
            #
            #   title
            #   section_title
            #   name
            #
            # This prevents section_title from becoming "".
            # =================================================

            section_title = get_section_title(
                section
            )

            # -------------------------------------------------
            # Validate section title
            # -------------------------------------------------

            if not section_title:

                print()
                print(
                    "WARNING: Empty section title"
                )

                print(
                    "Tender:",
                    tender_id
                )

                print(
                    "Section ID:",
                    section_id
                )

                print(
                    "Available section keys:",
                    list(section.keys())
                )

            units = build_section_units(
                section
            )

            for unit in units:

                subsection_id = unit.get(
                    "subsection_id"
                )

                subsection_title = unit.get(
                    "subsection_title"
                )

                content_items = unit.get(
                    "content",
                    []
                )

                # ------------------------------------------------
                # Convert content into one text stream.
                # ------------------------------------------------

                texts = []

                for item in content_items:

                    text = clean_text(
                        item.get(
                            "text",
                            ""
                        )
                    )

                    if text:

                        texts.append(
                            text
                        )

                if not texts:
                    continue

                complete_text = " ".join(
                    texts
                )

                words = complete_text.split()

                word_chunks = create_word_chunks(
                    words,
                    CHUNK_SIZE,
                    CHUNK_OVERLAP
                )

                for local_index, chunk_words in enumerate(
                    word_chunks
                ):

                    chunk_text = " ".join(
                        chunk_words
                    ).strip()

                    if not chunk_text:
                        continue

                    # ------------------------------------------------
                    # Page range
                    # ------------------------------------------------

                    chunk_pages = []

                    chunk_lower = chunk_text.lower()

                    for item in content_items:

                        item_text = clean_text(
                            item.get(
                                "text",
                                ""
                            )
                        )

                        page_no = item.get(
                            "page_no"
                        )

                        if (
                            item_text
                            and
                            page_no is not None
                            and
                            item_text.lower()
                            in chunk_lower
                        ):

                            chunk_pages.append(
                                page_no
                            )

                    # ------------------------------------------------
                    # If exact matching doesn't work,
                    # use the complete unit page range.
                    # ------------------------------------------------

                    if chunk_pages:

                        page_start = min(
                            chunk_pages
                        )

                        page_end = max(
                            chunk_pages
                        )

                    else:

                        page_start, page_end = get_page_range(
                            content_items
                        )

                    # ------------------------------------------------
                    # Chunk ID
                    # ------------------------------------------------

                    chunk_id = (
                        f"{tender_id}_"
                        f"{section_id}_"
                        f"chunk_"
                        f"{vector_counter:04d}"
                    )

                    # ------------------------------------------------
                    # Copy tender metadata
                    # ------------------------------------------------

                    metadata = {}

                    if isinstance(
                        tender_metadata,
                        dict
                    ):

                        metadata = json.loads(
                            json.dumps(
                                tender_metadata
                            )
                        )

                    # ------------------------------------------------
                    # Remove fields that stay at chunk level.
                    # ------------------------------------------------

                    metadata.pop(
                        "tender_id",
                        None
                    )

                    metadata.pop(
                        "bid_number",
                        None
                    )

                    # ------------------------------------------------
                    # Preserve subsection metadata
                    # ------------------------------------------------

                    metadata["subsection_id"] = (
                        subsection_id
                    )

                    metadata["subsection_title"] = (
                        subsection_title
                    )

                    # ------------------------------------------------
                    # Create chunk
                    # ------------------------------------------------

                    chunk = {

                        "chunk_id": chunk_id,

                        "tender_id": tender_id,

                        "bid_number": bid_number,

                        "section_id": section_id,

                        "section_title": section_title,

                        "subsection_id": subsection_id,

                        "subsection_title": subsection_title,

                        "page_start": page_start,

                        "page_end": page_end,

                        "text": chunk_text,

                        "word_count": len(
                            chunk_words
                        ),

                        "metadata": metadata,

                        "source": {

                            "document": bid_number,

                            "section": section_title,

                            "subsection": subsection_title,

                            "page_start": page_start,

                            "page_end": page_end

                        }
                    }

                    final_chunks.append(
                        chunk
                    )

                    vector_counter += 1

    return final_chunks


# ============================================================
# VALIDATE CHUNKS
# ============================================================

def validate_chunks(chunks):

    print()
    print("=" * 80)
    print("VALIDATING CHUNKS")
    print("=" * 80)

    if not chunks:

        raise ValueError(
            "No chunks were generated."
        )

    ids = set()

    subsection_count = 0

    no_subsection_count = 0

    empty_section_title_count = 0

    empty_subsection_title_count = 0

    section_title_map = {}

    for chunk in chunks:

        # ----------------------------------------------------
        # Chunk ID
        # ----------------------------------------------------

        chunk_id = chunk.get(
            "chunk_id"
        )

        if not chunk_id:

            raise ValueError(
                "Chunk without chunk_id found."
            )

        if chunk_id in ids:

            raise ValueError(
                f"Duplicate chunk_id: {chunk_id}"
            )

        ids.add(
            chunk_id
        )

        # ----------------------------------------------------
        # Section title validation
        # ----------------------------------------------------

        section_id = chunk.get(
            "section_id"
        )

        section_title = chunk.get(
            "section_title"
        )

        if not section_title:

            empty_section_title_count += 1

        else:

            # Check that the same section_id
            # always has the same title.

            if section_id in section_title_map:

                old_title = section_title_map[
                    section_id
                ]

                if old_title != section_title:

                    raise ValueError(
                        "Section title mismatch:\n"
                        f"Section ID: {section_id}\n"
                        f"Previous title: {old_title}\n"
                        f"Current title: {section_title}"
                    )

            else:

                section_title_map[
                    section_id
                ] = section_title

        # ----------------------------------------------------
        # Subsection validation
        # ----------------------------------------------------

        subsection_id = chunk.get(
            "subsection_id"
        )

        subsection_title = chunk.get(
            "subsection_title"
        )

        if subsection_id:

            subsection_count += 1

            # A subsection ID should have a title.

            if not subsection_title:

                empty_subsection_title_count += 1

        else:

            no_subsection_count += 1

            # Direct section content should have
            # no subsection title.

            if subsection_title:

                raise ValueError(
                    "Chunk has subsection_title "
                    "but no subsection_id:\n"
                    f"{chunk_id}"
                )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        "Total chunks:",
        len(chunks)
    )

    print(
        "Chunks with subsection:",
        subsection_count
    )

    print(
        "Chunks without subsection:",
        no_subsection_count
    )

    print(
        "Unique chunk IDs:",
        len(ids)
    )

    print(
        "Chunks with empty section_title:",
        empty_section_title_count
    )

    print(
        "Chunks with empty subsection_title:",
        empty_subsection_title_count
    )

    # --------------------------------------------------------
    # Section title must never be empty
    # --------------------------------------------------------

    if empty_section_title_count > 0:

        raise ValueError(
            "ERROR: Some chunks have an empty section_title. "
            "Check sections.json and section-title extraction."
        )

    # --------------------------------------------------------
    # Subsection with ID must have title
    # --------------------------------------------------------

    if empty_subsection_title_count > 0:

        raise ValueError(
            "ERROR: Some chunks have subsection_id "
            "but empty subsection_title."
        )

    # --------------------------------------------------------
    # Final success message
    # --------------------------------------------------------

    print()
    print(
        "All chunk metadata validations passed."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 80)
    print("SECTION-WISE SUBSECTION-AWARE CHUNKING")
    print("=" * 80)

    print()
    print("Input:")
    print(INPUT_FILE)

    print()
    print("Metadata:")
    print(METADATA_FILE)

    print()
    print("Output:")
    print(OUTPUT_FILE)

    print()
    print(
        f"Chunk size: {CHUNK_SIZE} words"
    )

    print(
        f"Chunk overlap: {CHUNK_OVERLAP} words"
    )

    # --------------------------------------------------------
    # Load sections
    # --------------------------------------------------------

    sections_data = load_json(
        INPUT_FILE
    )

    print()
    print(
        "Sections loaded successfully."
    )

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    if METADATA_FILE.exists():

        metadata_data = load_json(
            METADATA_FILE
        )

        metadata_index = build_metadata_index(
            metadata_data
        )

        print(
            "Tender metadata loaded:",
            len(metadata_index)
        )

    else:

        print(
            "Tender metadata file not found."
        )

        print(
            "Continuing without tender metadata."
        )

        metadata_index = {}

    # --------------------------------------------------------
    # Create chunks
    # --------------------------------------------------------

    chunks = create_chunks(
        sections_data,
        metadata_index
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_chunks(
        chunks
    )

    # --------------------------------------------------------
    # Final JSON
    # --------------------------------------------------------

    output = {

        "pipeline_stage": (
            "section_wise_subsection_aware_chunking"
        ),

        "chunking_method": (
            "section_subsection_based_word_chunking"
        ),

        "chunk_size_words": CHUNK_SIZE,

        "chunk_overlap_words": CHUNK_OVERLAP,

        "total_chunks": len(
            chunks
        ),

        "chunks": chunks
    }

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_json(
        OUTPUT_FILE,
        output
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("CHUNKING COMPLETED SUCCESSFULLY")
    print("=" * 80)

    print()
    print(
        "Total chunks:",
        len(chunks)
    )

    print()
    print(
        "Output file:"
    )

    print(
        OUTPUT_FILE
    )

    print()
    print("=" * 80)
    print("NEXT STAGE: EMBEDDING GENERATION")
    print("=" * 80)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()