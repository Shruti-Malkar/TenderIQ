import json
import os
import argparse
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

SECTIONS_FILE = "data/processed/sections/sections.json"

ENTITIES_FILE = "data/processed/entities/entities_final.json"

OUTPUT_DIR = "data/processed/metadata"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "tender_metadata.json"
)

# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Build tender metadata from sections and entities."
)

parser.add_argument(
    "--sections",
    default=SECTIONS_FILE,
    help="Path to sections.json"
)

parser.add_argument(
    "--entities",
    default=ENTITIES_FILE,
    help="Path to entities.json"
)

parser.add_argument(
    "--output",
    default=OUTPUT_FILE,
    help="Path where tender_metadata.json will be saved"
)

args = parser.parse_args()

SECTIONS_FILE = args.sections
ENTITIES_FILE = args.entities
OUTPUT_FILE = args.output

# ============================================================
# ENTITY LABEL GROUPS
# ============================================================

BUYER_LABELS = {
    "government department",
    "government ministry",
    "organization",
    "department"
}

LOCATION_LABELS = {
    "location",
    "address"
}

PRODUCT_LABELS = {
    "product",
    "equipment"
}

DOCUMENT_LABELS = {
    "required document",
    "certificate"
}

ELIGIBILITY_LABELS = {
    "experience_requirement",
    "technical requirement",
    "technical_requirement"
}

FINANCIAL_LABELS = {
    "tender value",
    "tender_value_reference",
    "tender fee"
}


# ============================================================
# LOAD JSON
# ============================================================

def load_json(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# REMOVE DUPLICATES
# ============================================================

def unique_values(values):

    result = []

    seen = set()

    for value in values:

        if not value:
            continue

        value = str(value).strip()

        key = value.lower()

        if key not in seen:

            seen.add(key)

            result.append(value)

    return result


# ============================================================
# BUILD EMPTY METADATA
# ============================================================

def create_empty_metadata():

    return {

        "tender_date": None,

        "tender_reference_number": None,

        "uin_number": None,

        "buyer_details": {

            "organizations": [],

            "departments": [],

            "ministries": [],

            "locations": [],

            "addresses": []

        },

        "item_details": {

            "products": [],

            "equipment": []

        },

        "eligibility": {

            "experience_requirements": [],

            "technical_requirements": []

        },

        "financial_details": {

            "tender_values": [],

            "tender_fee": []

        },

        "documents_required": [],

        "certificates": []

    }


# ============================================================
# ADD ENTITY TO METADATA
# ============================================================

def add_entity(metadata, entity):

    label = entity.get("label", "").strip().lower()

    text = entity.get("text", "").strip()

    if not text:
        return


    # --------------------------------------------------------
    # TENDER DATE
    # --------------------------------------------------------

    if label == "tender_date":

        metadata["tender_date"] = text

        return


    # --------------------------------------------------------
    # TENDER REFERENCE NUMBER
    # --------------------------------------------------------

    if label == "tender_reference_number":

        metadata["tender_reference_number"] = text

        return


    # --------------------------------------------------------
    # UIN NUMBER
    # --------------------------------------------------------

    if label == "uin_number":

        metadata["uin_number"] = text

        return


    # --------------------------------------------------------
    # BUYER INFORMATION
    # --------------------------------------------------------

    if label == "organization":

        metadata["buyer_details"]["organizations"].append(text)

        return


    if label == "government department":

        metadata["buyer_details"]["departments"].append(text)

        return


    if label == "department":

        metadata["buyer_details"]["departments"].append(text)

        return


    if label == "government ministry":

        metadata["buyer_details"]["ministries"].append(text)

        return


    # --------------------------------------------------------
    # LOCATION
    # --------------------------------------------------------

    if label == "location":

        metadata["buyer_details"]["locations"].append(text)

        return


    if label == "address":

        metadata["buyer_details"]["addresses"].append(text)

        return


    # --------------------------------------------------------
    # PRODUCTS / EQUIPMENT
    # --------------------------------------------------------

    if label == "product":

        metadata["item_details"]["products"].append(text)

        return


    if label == "equipment":

        metadata["item_details"]["equipment"].append(text)

        return


    # --------------------------------------------------------
    # ELIGIBILITY
    # --------------------------------------------------------

    if label == "experience_requirement":

        metadata["eligibility"]["experience_requirements"].append(text)

        return


    if label in {
        "technical requirement",
        "technical_requirement"
    }:

        metadata["eligibility"]["technical_requirements"].append(text)

        return


    # --------------------------------------------------------
    # FINANCIAL INFORMATION
    # --------------------------------------------------------

    if label in {
        "tender value",
        "tender_value_reference"
    }:

        metadata["financial_details"]["tender_values"].append(text)

        return


    if label == "tender fee":

        metadata["financial_details"]["tender_fee"].append(text)

        return


    # --------------------------------------------------------
    # DOCUMENTS
    # --------------------------------------------------------

    if label == "required document":

        metadata["documents_required"].append(text)

        return


    if label == "certificate":

        metadata["certificates"].append(text)

        return


# ============================================================
# CLEAN METADATA
# ============================================================

def clean_metadata(metadata):

    metadata["buyer_details"]["organizations"] = unique_values(
        metadata["buyer_details"]["organizations"]
    )

    metadata["buyer_details"]["departments"] = unique_values(
        metadata["buyer_details"]["departments"]
    )

    metadata["buyer_details"]["ministries"] = unique_values(
        metadata["buyer_details"]["ministries"]
    )

    metadata["buyer_details"]["locations"] = unique_values(
        metadata["buyer_details"]["locations"]
    )

    metadata["buyer_details"]["addresses"] = unique_values(
        metadata["buyer_details"]["addresses"]
    )

    metadata["item_details"]["products"] = unique_values(
        metadata["item_details"]["products"]
    )

    metadata["item_details"]["equipment"] = unique_values(
        metadata["item_details"]["equipment"]
    )

    metadata["eligibility"]["experience_requirements"] = unique_values(
        metadata["eligibility"]["experience_requirements"]
    )

    metadata["eligibility"]["technical_requirements"] = unique_values(
        metadata["eligibility"]["technical_requirements"]
    )

    metadata["financial_details"]["tender_values"] = unique_values(
        metadata["financial_details"]["tender_values"]
    )

    metadata["financial_details"]["tender_fee"] = unique_values(
        metadata["financial_details"]["tender_fee"]
    )

    metadata["documents_required"] = unique_values(
        metadata["documents_required"]
    )

    metadata["certificates"] = unique_values(
        metadata["certificates"]
    )

    return metadata


# ============================================================
# BUILD SECTION METADATA
# ============================================================

def build_sections(tender):

    sections = []

    for section in tender.get("sections", []):

        section_data = {

            "section_id": section.get("section_id"),

            "section_title": section.get("title"),

            "page_range": {

                "start": None,

                "end": None

            },

            "content": []

        }


        pages = []


        for item in section.get("content", []):

            page_no = item.get("page_no")

            text = item.get("text", "").strip()

            if page_no is not None:

                pages.append(page_no)


            if text:

                section_data["content"].append({

                    "type": item.get("type"),

                    "text": text,

                    "page_no": page_no

                })


        if pages:

            section_data["page_range"]["start"] = min(pages)

            section_data["page_range"]["end"] = max(pages)


        sections.append(section_data)


    return sections


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print("TENDER METADATA BUILDER")

    print("=" * 70)


    # --------------------------------------------------------
    # Load sections
    # --------------------------------------------------------

    sections_data = load_json(SECTIONS_FILE)

    tenders = sections_data.get("tenders", [])

    print("Tenders loaded:", len(tenders))


    # --------------------------------------------------------
    # Load entities
    # --------------------------------------------------------

    entities = load_json(ENTITIES_FILE)

    print("Entities loaded:", len(entities))


    # --------------------------------------------------------
    # Group entities by tender
    # --------------------------------------------------------

    entities_by_tender = defaultdict(list)


    for entity in entities:

        tender_id = entity.get("tender_id")

        if tender_id:

            entities_by_tender[tender_id].append(entity)


    # --------------------------------------------------------
    # Build final metadata
    # --------------------------------------------------------

    final_output = {

        "pipeline_stage": "metadata_generation",

        "source_sections": SECTIONS_FILE,

        "source_entities": ENTITIES_FILE,

        "tenders": []

    }


    for tender in tenders:

        tender_id = tender.get("tender_id")

        bid_number = tender.get("bid_number")


        print("\nProcessing:", tender_id)

        print("Bid:", bid_number)


        metadata = create_empty_metadata()


        # ----------------------------------------------------
        # Add entities
        # ----------------------------------------------------

        tender_entities = entities_by_tender.get(
            tender_id,
            []
        )


        for entity in tender_entities:

            add_entity(
                metadata,
                entity
            )


        # ----------------------------------------------------
        # Clean duplicates
        # ----------------------------------------------------

        metadata = clean_metadata(metadata)


        # ----------------------------------------------------
        # Build tender object
        # ----------------------------------------------------

        tender_output = {

            "tender_id": tender_id,

            "bid_number": bid_number,

            "page_range": tender.get(
                "page_range",
                {}
            ),

            "metadata": metadata,

            "sections": build_sections(tender)

        }


        final_output["tenders"].append(
            tender_output
        )


        print(
            "Entities used:",
            len(tender_entities)
        )


        print(
            "Sections:",
            len(tender.get("sections", []))
        )


    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    output_directory = os.path.dirname(OUTPUT_FILE)

    if output_directory:
        os.makedirs(
            output_directory,
            exist_ok=True
        )


    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_output,
            file,
            indent=2,
            ensure_ascii=False
        )


    # --------------------------------------------------------
    # Finished
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("METADATA GENERATION COMPLETED")

    print("=" * 70)

    print(
        "Output file:",
        OUTPUT_FILE
    )

    print(
        "Total tenders:",
        len(final_output["tenders"])
    )


if __name__ == "__main__":

    main()