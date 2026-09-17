import argparse
import json
import os
from collections import defaultdict

from gliner import GLiNER


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/sections/sections.json"

OUTPUT_FILE = "data/processed/entities/entities.json"

# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Extract entities from tender sections using GLiNER."
)

parser.add_argument(
    "--input",
    default=INPUT_FILE,
    help="Path to sections.json"
)

parser.add_argument(
    "--output",
    default=OUTPUT_FILE,
    help="Path where entities.json will be saved"
)

args = parser.parse_args()

INPUT_FILE = args.input
OUTPUT_FILE = args.output


# ============================================================
# GLiNER ENTITY LABELS
# ============================================================

ENTITY_LABELS = [
    "organization",
    "government ministry",
    "government department",
    "person",
    "location",
    "address",

    "product",
    "equipment",
    "quantity",
    "unit",

    "date",
    "deadline",
    "duration",

    "financial amount",
    "tender value",
    "tender fee",
    "earnest money deposit",
    "security amount",

    "required document",
    "certificate",

    "experience requirement",
    "turnover requirement",
    "technical requirement",
    "eligibility requirement"
]


# ============================================================
# FIELD MAPPING
# ============================================================

FIELD_MAPPING = {
    "Dated": "tender_date",
    "Bid Number": "tender_reference_number",
    "UIN Number": "uin_number"
}


# ============================================================
# LOAD GLiNER
# ============================================================

print("=" * 70)
print("Loading GLiNER model...")
print("=" * 70)

model = GLiNER.from_pretrained(
    "urchade/gliner_small-v2.1"
)

print("GLiNER model loaded successfully!")


# ============================================================
# LOAD sections.json
# ============================================================

print("\nLoading sections.json...")

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    data = json.load(file)

print("sections.json loaded successfully!")


# ============================================================
# GET TENDERS
# ============================================================

tenders = data.get("tenders", [])

print("Total tenders:", len(tenders))


# ============================================================
# STORAGE
# ============================================================

all_entities = []


# ============================================================
# PROCESS EVERY TENDER
# ============================================================

for tender in tenders:

    tender_id = tender.get("tender_id")

    bid_number = tender.get("bid_number")

    print("\n")
    print("#" * 70)
    print("PROCESSING TENDER")
    print("#" * 70)

    print("Tender ID:", tender_id)
    print("Bid Number:", bid_number)


    # ========================================================
    # PROCESS EVERY SECTION
    # ========================================================

    for section in tender.get("sections", []):

        section_id = section.get("section_id")

        section_title = section.get("title")

        print("\n" + "-" * 70)
        print("SECTION:", section_title)
        print("SECTION ID:", section_id)
        print("-" * 70)


        # ====================================================
        # PAGE-WISE PARAGRAPH STORAGE
        # ====================================================

        page_text = defaultdict(list)


        # ====================================================
        # PROCESS CONTENT
        # ====================================================

        for item in section.get("content", []):

            item_type = item.get("type")

            page_no = item.get("page_no")

            text = item.get(
                "text",
                ""
            ).strip()


            # ------------------------------------------------
            # FIELD OBJECT
            # ------------------------------------------------

            if item_type == "field":

                key = item.get("key")

                value = item.get("value")


                # --------------------------------------------
                # Only process fields with a key and value
                # --------------------------------------------

                if key and value:

                    label = FIELD_MAPPING.get(key)


                    # ----------------------------------------
                    # If this is a field we recognize
                    # ----------------------------------------

                    if label:

                        entity_record = {
                            "tender_id": tender_id,
                            "bid_number": bid_number,
                            "section_id": section_id,
                            "section_title": section_title,
                            "page_no": page_no,
                            "text": str(value).strip(),
                            "label": label,
                            "score": 1.0,
                            "source": "field"
                        }

                        all_entities.append(
                            entity_record
                        )

                        print("\n[FIELD ENTITY]")

                        print(
                            "Key:",
                            key
                        )

                        print(
                            "Value:",
                            value
                        )

                        print(
                            "Label:",
                            label
                        )


                # --------------------------------------------
                # Do NOT send fields to GLiNER
                # --------------------------------------------

                continue


            # ------------------------------------------------
            # TEXT / TABLE ROW OBJECT
            # ------------------------------------------------

            if item_type in ("paragraph", "table_row"):

                if text and page_no is not None:

                    page_text[page_no].append(text)


        # ====================================================
        # RUN GLiNER ON PARAGRAPHS
        # ====================================================

        for page_no, texts in page_text.items():

            page_content = "\n".join(texts)


            print("\n" + "=" * 60)
            print("PAGE:", page_no)
            print("=" * 60)


            print("\n--- GLiNER PROCESSING ---")


            entities = model.predict_entities(
                page_content,
                ENTITY_LABELS,
                threshold=0.5
            )


            # ------------------------------------------------
            # No entities
            # ------------------------------------------------

            if not entities:

                print("No entities found.")

                continue


            # ------------------------------------------------
            # Process GLiNER entities
            # ------------------------------------------------

            for entity in entities:

                entity_record = {
                    "tender_id": tender_id,
                    "bid_number": bid_number,
                    "section_id": section_id,
                    "section_title": section_title,
                    "page_no": page_no,
                    "text": entity["text"],
                    "label": entity["label"],
                    "score": round(
                        entity["score"],
                        3
                    ),
                    "source": "gliner"
                }


                all_entities.append(
                    entity_record
                )


                print("\n[GLiNER ENTITY]")

                print(
                    "Text:",
                    entity_record["text"]
                )

                print(
                    "Label:",
                    entity_record["label"]
                )

                print(
                    "Score:",
                    entity_record["score"]
                )


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

output_directory = os.path.dirname(
    OUTPUT_FILE
)

os.makedirs(
    output_directory,
    exist_ok=True
)


# ============================================================
# SAVE ENTITIES
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        all_entities,
        file,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("ENTITY EXTRACTION COMPLETED")
print("=" * 70)

print(
    "Total tenders processed:",
    len(tenders)
)

print(
    "Total entities extracted:",
    len(all_entities)
)

print(
    "Output file:",
    OUTPUT_FILE
)

print("=" * 70)