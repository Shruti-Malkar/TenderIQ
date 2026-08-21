import json
import os
import re


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/metadata/tender_metadata.json"

OUTPUT_DIR = "data/processed/chunks"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "chunks.json"
)

# Maximum words allowed in one chunk
CHUNK_SIZE = 300

# Number of words to overlap between chunks
CHUNK_OVERLAP = 50


# ============================================================
# LOAD JSON
# ============================================================

def load_json(file_path):

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"Input file not found:\n{file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# CLEAN TEXT
# ============================================================

def clean_text(text):

    if not text:
        return ""

    # Replace multiple spaces/newlines/tabs
    # with a single space
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# SPLIT LARGE TEXT
# ============================================================

def split_large_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    words = text.split()

    # Text already fits inside one chunk
    if len(words) <= chunk_size:

        return [text]

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + chunk_size,
            len(words)
        )

        chunk_words = words[start:end]

        chunk = " ".join(
            chunk_words
        )

        chunks.append(chunk)

        # Finished
        if end >= len(words):

            break

        # Move forward while keeping overlap
        start = end - overlap

    return chunks


# ============================================================
# CREATE SECTION CHUNKS
# ============================================================

def create_section_chunks(section):

    section_items = section.get(
        "content",
        []
    )

    if not section_items:

        return []

    chunks = []

    current_items = []

    current_word_count = 0


    # --------------------------------------------------------
    # Process every item in the section
    # --------------------------------------------------------

    for item in section_items:

        text = clean_text(
            item.get(
                "text",
                ""
            )
        )

        page_no = item.get(
            "page_no"
        )

        item_type = item.get(
            "type"
        )

        if not text:

            continue


        item_word_count = len(
            text.split()
        )


        # ====================================================
        # LARGE INDIVIDUAL ITEM
        # ====================================================

        if item_word_count > CHUNK_SIZE:

            # Save current chunk first
            if current_items:

                chunks.append(
                    current_items
                )

                current_items = []

                current_word_count = 0


            # Split large item
            small_chunks = split_large_text(
                text
            )

            for small_chunk in small_chunks:

                chunks.append([
                    {
                        "text": small_chunk,
                        "page_no": page_no,
                        "type": item_type
                    }
                ])

            continue


        # ====================================================
        # CHECK CHUNK SIZE
        # ====================================================

        if (
            current_word_count
            + item_word_count
            > CHUNK_SIZE
            and current_items
        ):

            # Save current chunk
            chunks.append(
                current_items
            )


            # =================================================
            # CREATE OVERLAP
            # =================================================

            overlap_items = []

            overlap_words = 0


            for previous_item in reversed(
                current_items
            ):

                previous_text = previous_item.get(
                    "text",
                    ""
                )

                previous_word_count = len(
                    previous_text.split()
                )


                if (
                    overlap_words
                    + previous_word_count
                    > CHUNK_OVERLAP
                ):

                    break


                overlap_items.insert(
                    0,
                    previous_item
                )

                overlap_words += (
                    previous_word_count
                )


            current_items = overlap_items

            current_word_count = overlap_words


        # ====================================================
        # ADD ITEM TO CURRENT CHUNK
        # ====================================================

        current_items.append({

            "text": text,

            "page_no": page_no,

            "type": item_type

        })

        current_word_count += item_word_count


    # ========================================================
    # SAVE REMAINING ITEMS
    # ========================================================

    if current_items:

        chunks.append(
            current_items
        )


    return chunks


# ============================================================
# BUILD FINAL CHUNK OBJECT
# ============================================================

def build_chunk(
    tender,
    section,
    chunk_items,
    chunk_index
):

    texts = []

    page_numbers = []


    # --------------------------------------------------------
    # Collect text and page numbers
    # --------------------------------------------------------

    for item in chunk_items:

        text = item.get(
            "text",
            ""
        )

        if text:

            texts.append(text)


        page_no = item.get(
            "page_no"
        )

        if page_no is not None:

            page_numbers.append(
                page_no
            )


    # --------------------------------------------------------
    # Combine text
    # --------------------------------------------------------

    chunk_text = "\n".join(
        texts
    )


    # --------------------------------------------------------
    # Determine page range
    # --------------------------------------------------------

    if page_numbers:

        page_start = min(
            page_numbers
        )

        page_end = max(
            page_numbers
        )

    else:

        page_start = None

        page_end = None


    # ========================================================
    # IMPORTANT: CORRECT CHUNK ID
    # ========================================================
    #
    # section_id already contains:
    #
    # tender_001_section_001
    #
    # Therefore DON'T add tender_id again.
    #
    # Correct:
    #
    # tender_001_section_001_chunk_0000
    #
    # ========================================================

    chunk_id = (
        f"{section['section_id']}_"
        f"chunk_{chunk_index:04d}"
    )


    # --------------------------------------------------------
    # Get tender metadata
    # --------------------------------------------------------

    tender_metadata = tender.get(
        "metadata",
        {}
    )


    # --------------------------------------------------------
    # Build final chunk
    # --------------------------------------------------------

    chunk = {

        "chunk_id": chunk_id,

        "tender_id": tender.get(
            "tender_id"
        ),

        "bid_number": tender.get(
            "bid_number"
        ),

        "section_id": section.get(
            "section_id"
        ),

        "section_title": section.get(
            "section_title"
        ),

        "page_start": page_start,

        "page_end": page_end,

        "text": chunk_text,

        "word_count": len(
            chunk_text.split()
        ),

        "metadata": {

            "tender_date": tender_metadata.get(
                "tender_date"
            ),

            "tender_reference_number":
                tender_metadata.get(
                    "tender_reference_number"
                ),

            "uin_number":
                tender_metadata.get(
                    "uin_number"
                ),

            "buyer_details":
                tender_metadata.get(
                    "buyer_details",
                    {}
                ),

            "item_details":
                tender_metadata.get(
                    "item_details",
                    {}
                ),

            "eligibility":
                tender_metadata.get(
                    "eligibility",
                    {}
                ),

            "financial_details":
                tender_metadata.get(
                    "financial_details",
                    {}
                ),

            "documents_required":
                tender_metadata.get(
                    "documents_required",
                    []
                ),

            "certificates":
                tender_metadata.get(
                    "certificates",
                    []
                )

        },

        "source": {

            "document": tender.get(
                "bid_number"
            ),

            "section": section.get(
                "section_title"
            ),

            "page_start": page_start,

            "page_end": page_end

        }

    }


    return chunk


# ============================================================
# CREATE ALL CHUNKS
# ============================================================

def create_all_chunks(data):

    all_chunks = []

    tenders = data.get(
        "tenders",
        []
    )


    print()

    print("=" * 80)

    print("SECTION-WISE CHUNKING")

    print("=" * 80)

    print(
        "Total tenders:",
        len(tenders)
    )


    # ========================================================
    # PROCESS EACH TENDER
    # ========================================================

    for tender in tenders:

        tender_id = tender.get(
            "tender_id"
        )

        bid_number = tender.get(
            "bid_number"
        )


        print()

        print("-" * 80)

        print(
            "TENDER:",
            tender_id
        )

        print(
            "BID NUMBER:",
            bid_number
        )

        print("-" * 80)


        sections = tender.get(
            "sections",
            []
        )

        tender_chunk_count = 0


        # ====================================================
        # PROCESS EACH SECTION
        # ====================================================

        for section in sections:

            section_id = section.get(
                "section_id"
            )

            section_title = section.get(
                "section_title"
            )


            print()

            print(
                "SECTION:",
                section_title
            )

            print(
                "SECTION ID:",
                section_id
            )


            section_chunks = create_section_chunks(
                section
            )


            print(
                "Chunks created:",
                len(section_chunks)
            )


            # ------------------------------------------------
            # BUILD FINAL CHUNK OBJECTS
            # ------------------------------------------------

            for index, chunk_items in enumerate(
                section_chunks
            ):

                chunk = build_chunk(

                    tender=tender,

                    section=section,

                    chunk_items=chunk_items,

                    chunk_index=index

                )


                all_chunks.append(
                    chunk
                )


                tender_chunk_count += 1


        print()

        print(
            "Total chunks for tender:",
            tender_chunk_count
        )


    return all_chunks


# ============================================================
# SAVE CHUNKS
# ============================================================

def save_chunks(chunks):

    # Create output directory
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    output_data = {

        "pipeline_stage":
            "section_wise_chunking",

        "chunking_method":
            "section_based_word_chunking",

        "chunk_size_words":
            CHUNK_SIZE,

        "chunk_overlap_words":
            CHUNK_OVERLAP,

        "total_chunks":
            len(chunks),

        "chunks":
            chunks

    }


    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(

            output_data,

            file,

            indent=2,

            ensure_ascii=False

        )


    print()

    print("=" * 80)

    print("CHUNKING COMPLETED")

    print("=" * 80)

    print(
        "Total chunks:",
        len(chunks)
    )

    print(
        "Output file:",
        OUTPUT_FILE
    )

    print("=" * 80)


# ============================================================
# INSPECT SAMPLE CHUNKS
# ============================================================

def inspect_chunks(chunks):

    print()

    print("=" * 80)

    print("SAMPLE CHUNKS")

    print("=" * 80)


    # Show first 3 chunks
    for chunk in chunks[:3]:

        print()

        print("-" * 80)

        print(
            "Chunk ID:",
            chunk["chunk_id"]
        )

        print(
            "Tender:",
            chunk["tender_id"]
        )

        print(
            "Bid Number:",
            chunk["bid_number"]
        )

        print(
            "Section:",
            chunk["section_title"]
        )

        print(
            "Pages:",
            chunk["page_start"],
            "-",
            chunk["page_end"]
        )

        print(
            "Word count:",
            chunk["word_count"]
        )

        print()

        print("TEXT:")

        print(
            chunk["text"]
        )


    print()

    print("=" * 80)


# ============================================================
# VALIDATE CHUNK IDs
# ============================================================

def validate_chunk_ids(chunks):

    print()

    print("=" * 80)

    print("VALIDATING CHUNK IDS")

    print("=" * 80)


    seen_ids = set()

    duplicate_ids = []


    for chunk in chunks:

        chunk_id = chunk.get(
            "chunk_id"
        )


        if chunk_id in seen_ids:

            duplicate_ids.append(
                chunk_id
            )

        else:

            seen_ids.add(
                chunk_id
            )


    if duplicate_ids:

        print(
            "WARNING: Duplicate chunk IDs found:",
            len(duplicate_ids)
        )

        for chunk_id in duplicate_ids[:10]:

            print(
                chunk_id
            )

    else:

        print(
            "All chunk IDs are unique."
        )


    # --------------------------------------------------------
    # Check duplicate tender ID in chunk ID
    # --------------------------------------------------------

    bad_ids = []


    for chunk in chunks:

        chunk_id = chunk.get(
            "chunk_id",
            ""
        )

        tender_id = chunk.get(
            "tender_id",
            ""
        )

        section_id = chunk.get(
            "section_id",
            ""
        )


        expected_prefix = (
            f"{section_id}_chunk_"
        )


        if not chunk_id.startswith(
            expected_prefix
        ):

            bad_ids.append(
                chunk_id
            )


    if bad_ids:

        print()

        print(
            "WARNING: Incorrect chunk IDs:",
            len(bad_ids)
        )

        for chunk_id in bad_ids[:10]:

            print(
                chunk_id
            )

    else:

        print(
            "All chunk IDs have the correct format."
        )


    print(
        "Validation completed."
    )

    print("=" * 80)


# ============================================================
# MAIN
# ============================================================

def main():

    print()

    print("=" * 80)

    print(
        "TENDER DOCUMENT CHUNKING PIPELINE"
    )

    print("=" * 80)


    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    print()

    print(
        "Loading:",
        INPUT_FILE
    )


    data = load_json(
        INPUT_FILE
    )


    print(
        "Metadata loaded successfully."
    )


    # --------------------------------------------------------
    # Create chunks
    # --------------------------------------------------------

    chunks = create_all_chunks(
        data
    )


    # --------------------------------------------------------
    # Validate IDs
    # --------------------------------------------------------

    validate_chunk_ids(
        chunks
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_chunks(
        chunks
    )


    # --------------------------------------------------------
    # Inspect
    # --------------------------------------------------------

    inspect_chunks(
        chunks
    )


    print()

    print(
        "CHUNKING PIPELINE FINISHED."
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()