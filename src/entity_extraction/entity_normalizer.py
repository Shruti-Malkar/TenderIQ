import json
import os
import re


# ============================================================
# FILE PATHS
# ============================================================

INPUT_FILE = "data/processed/entities/entities_validated.json"

SECTIONS_FILE = "data/processed/sections/sections.json"

OUTPUT_FILE = "data/processed/entities/entities_final.json"

REMOVED_FILE = (
    "data/processed/entities/normalization_removed.json"
)


# ============================================================
# LOAD ENTITIES
# ============================================================

print("=" * 70)
print("ENTITY NORMALIZATION")
print("=" * 70)


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    entities = json.load(file)


print(
    "Input entities:",
    len(entities)
)


# ============================================================
# LOAD SECTIONS
# ============================================================

with open(
    SECTIONS_FILE,
    "r",
    encoding="utf-8"
) as file:

    sections_data = json.load(file)


print(
    "Sections loaded successfully"
)


# ============================================================
# BUILD CONTEXT
# ============================================================

page_context = {}


for tender in sections_data.get(
    "tenders",
    []
):

    tender_id = tender.get(
        "tender_id"
    )

    for section in tender.get(
        "sections",
        []
    ):

        section_id = section.get(
            "section_id"
        )

        for item in section.get(
            "content",
            []
        ):

            page_no = item.get(
                "page_no"
            )

            text = item.get(
                "text",
                ""
            ).strip()

            if page_no is None:
                continue

            if not text:
                continue

            key = (
                tender_id,
                section_id,
                page_no
            )

            if key not in page_context:

                page_context[key] = []

            page_context[key].append(
                text
            )


# ============================================================
# CONVERT PAGE CONTEXT TO STRING
# ============================================================

for key in page_context:

    page_context[key] = "\n".join(
        page_context[key]
    )


# ============================================================
# HELPER: GET CONTEXT
# ============================================================

def get_context(entity):

    key = (
        entity.get("tender_id"),
        entity.get("section_id"),
        entity.get("page_no")
    )

    return page_context.get(
        key,
        ""
    )


# ============================================================
# GENERIC PERSON ROLES
# ============================================================

PERSON_ROLES = {

    "director",
    "buyer",
    "bidder",
    "beneficiary",
    "seller",
    "supplier",
    "manufacturer",
    "contractor",
    "auditor",
    "officer",
    "inspecting officer",
    "inspection officer",
    "authorized officer",
    "competent authority",
    "authority",
    "agency",
    "vendor",
    "successful bidder",
    "bidder / oem",
    "oem",
    "statutory auditor",
    "cost auditor",
    "statutory auditor or cost auditor",
    "buyer organization"
}


# ============================================================
# GENERIC ORGANIZATION WORDS
# ============================================================

GENERIC_ORGANIZATIONS = {

    "organization",
    "organisation",
    "buyer organization",
    "buyer organisation",
    "buyer",
    "bidder",
    "supplier",
    "manufacturer",
    "contractor"
}


# ============================================================
# KNOWN NON-PERSON PHRASES
# ============================================================

NON_PERSON_PHRASES = {

    "amrit mahotsav",
    "make in india",
    "preference to make in india products",
    "part of service delivery",
    "service delivery",
    "buyer organization",
    "buyer organisation",
    "nominated inspection authority",
    "nominated inspection agency",
    "nominated external inspection agency",
    "competent authority",
    "valid supporting document"
}


# ============================================================
# PERSON NAME CHECK
# ============================================================

def looks_like_real_person(text):

    lower = text.lower().strip()

    # --------------------------------------------------------
    # Known non-person phrases
    # --------------------------------------------------------

    if lower in NON_PERSON_PHRASES:
        return False

    # --------------------------------------------------------
    # Generic roles
    # --------------------------------------------------------

    if lower in PERSON_ROLES:
        return False

    # --------------------------------------------------------
    # Titles
    # --------------------------------------------------------

    titles = [
        "dr.",
        "mr.",
        "mrs.",
        "ms.",
        "shri",
        "smt.",
        "prof."
    ]

    for title in titles:

        if lower.startswith(title):
            return True

    # --------------------------------------------------------
    # Person names usually contain at least 2 words
    # --------------------------------------------------------

    words = text.split()

    if len(words) < 2:
        return False

    if len(words) > 5:
        return False

    # --------------------------------------------------------
    # Words that indicate non-person text
    # --------------------------------------------------------

    blocked = {

        "department",
        "ministry",
        "office",
        "authority",
        "agency",
        "organization",
        "organisation",
        "document",
        "certificate",
        "road",
        "product",
        "products",
        "service",
        "services",
        "delivery",
        "research",
        "development",
        "equipment",
        "technology",
        "government",
        "bid",
        "tender",
        "manufacturer",
        "supplier",
        "buyer",
        "bidder",
        "seller",
        "vendor",
        "location",
        "address"
    }

    for word in words:

        clean_word = word.lower().strip(
            ".,()/-"
        )

        if clean_word in blocked:
            return False

    return True


# ============================================================
# DATE
# ============================================================

def looks_like_date(text):

    patterns = [

        r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",

        r"\b\d{1,2}\s+[A-Za-z]+\s+\d{4}\b"

    ]

    for pattern in patterns:

        if re.search(
            pattern,
            text
        ):

            return True

    return False


# ============================================================
# MONEY
# ============================================================

def looks_like_money(text):

    lower = text.lower()

    patterns = [

        r"\brs\.?\s*\d",

        r"\brs\s+\d",

        r"\binr\s*\d",

        r"\d+\s*(crore|crores)",

        r"\d+\s*(lakh|lakhs)",

        r"\d+\s*(million|billion)"

    ]

    for pattern in patterns:

        if re.search(
            pattern,
            lower
        ):

            return True

    return False


# ============================================================
# NORMALIZE ENTITY
# ============================================================

def normalize_entity(entity):

    text = entity.get(
        "text",
        ""
    ).strip()

    label = entity.get(
        "label",
        ""
    ).strip()

    lower = text.lower()

    context = get_context(
        entity
    )

    context_lower = context.lower()


    # ========================================================
    # EMPTY
    # ========================================================

    if not text:
        return None


    # ========================================================
    # REMOVE KNOWN NON-PERSON PHRASES
    # ========================================================

    if lower in NON_PERSON_PHRASES:

        # Only remove if GLiNER incorrectly classified it
        # as a person or as a generic entity.

        if label in {
            "person",
            "organization",
            "product",
            "document",
            "required document"
        }:

            return None


    # ========================================================
    # PERSON
    # ========================================================

    if label == "person":

        # Remove generic roles

        if lower in PERSON_ROLES:
            return None

        # Remove known non-person phrases

        if lower in NON_PERSON_PHRASES:
            return None

        # Remove obvious role phrases

        if (
            "bidder" in lower
            or "buyer" in lower
            or "officer" in lower
            or "auditor" in lower
            or "authority" in lower
            or "agency" in lower
        ):

            return None

        # Only retain if it resembles an actual name

        if looks_like_real_person(text):

            return "person"

        return None


    # ========================================================
    # IRDE SPECIAL CASE
    # ========================================================

    if lower == "irde":

        # IRDE appears in this tender as an institution/
        # department, not a ministry.

        if (
            "department" in context_lower
            or "director" in context_lower
            or "office of dg" in context_lower
            or "ministry of defence" in context_lower
        ):

            return "government department"

        return "organization"


    # ========================================================
    # GOVERNMENT MINISTRY
    # ========================================================

    if label == "government ministry":

        # Generic ministry words are not useful entities

        if lower in {
            "ministry",
            "nodal ministry",
            "relevant ministry",
            "concerned ministry"
        }:

            return None

        # Actual ministry name

        if "ministry" in lower:

            return "government ministry"

        return "government ministry"


    # ========================================================
    # GOVERNMENT DEPARTMENT
    # ========================================================

    if label == "government department":

        if lower in {
            "department",
            "concerned department",
            "relevant department"
        }:

            return None

        if "department" in lower:

            return "government department"

        return "government department"


    # ========================================================
    # ORGANIZATION
    # ========================================================

    if label == "organization":

        if lower in GENERIC_ORGANIZATIONS:

            return None

        if lower in NON_PERSON_PHRASES:

            return None

        # "Buyer organization" is a role/concept,
        # not the organization's actual name.

        if "buyer organization" in lower:

            return None

        if lower == "oem":

            return "organization"

        return "organization"


    # ========================================================
    # LOCATION
    # ========================================================

    if label == "location":

        return "location"


    # ========================================================
    # ADDRESS
    # ========================================================

    if label == "address":

        return "address"


    # ========================================================
    # CERTIFICATE
    # ========================================================

    if label == "certificate":

        return "certificate"


    # ========================================================
    # REQUIRED DOCUMENT
    # ========================================================

    if label == "required document":

        return "required document"


    # ========================================================
    # PRODUCT
    # ========================================================

    if label == "product":

        # Generic phrases

        if lower in {
            "product",
            "products",
            "primary product"
        }:

            return None

        # These are not products

        if (
            "service delivery" in lower
            or lower == "part of service delivery"
        ):

            return None

        return "product"


    # ========================================================
    # TENDER VALUE
    # ========================================================

    if label == "tender value":

        # Example:
        #
        # Three orders of at least 15% each
        #
        # is an experience requirement, not a tender value.

        if (
            "orders" in lower
            and "%" in text
        ):

            return "experience_requirement"

        if (
            "estimated bid value" in lower
            and not looks_like_money(text)
        ):

            return "tender_value_reference"

        return "tender value"


    # ========================================================
    # FINANCIAL AMOUNT
    # ========================================================

    if label == "financial amount":

        if looks_like_money(text):

            return "financial amount"

        return "financial amount"


    # ========================================================
    # DATE
    # ========================================================

    if label == "date":

        if looks_like_date(text):

            return "date"

        return "date"


    # ========================================================
    # OTHER LABELS
    # ========================================================

    return label


# ============================================================
# PROCESS ENTITIES
# ============================================================

final_entities = []

removed_entities = []


for entity in entities:

    old_label = entity.get(
        "label",
        ""
    )


    new_label = normalize_entity(
        entity
    )


    # ========================================================
    # REMOVE
    # ========================================================

    if new_label is None:

        removed_entities.append({

            "entity": entity,

            "reason":
                "invalid_or_generic_entity"

        })

        continue


    # ========================================================
    # COPY ENTITY
    # ========================================================

    new_entity = entity.copy()

    new_entity["label"] = new_label

    new_entity["normalized"] = True


    # ========================================================
    # ORIGINAL LABEL
    # ========================================================

    if old_label != new_label:

        new_entity[
            "original_label"
        ] = old_label


    final_entities.append(
        new_entity
    )


# ============================================================
# DEDUPLICATION
# ============================================================

unique_entities = []

seen = set()


for entity in final_entities:

    key = (

        entity.get(
            "tender_id"
        ),

        entity.get(
            "section_id"
        ),

        entity.get(
            "page_no"
        ),

        entity.get(
            "text",
            ""
        ).lower().strip(),

        entity.get(
            "label"
        )

    )


    if key in seen:

        removed_entities.append({

            "entity": entity,

            "reason":
                "duplicate"

        })

        continue


    seen.add(key)

    unique_entities.append(
        entity
    )


# ============================================================
# SAVE FINAL FILE
# ============================================================

os.makedirs(
    os.path.dirname(
        OUTPUT_FILE
    ),
    exist_ok=True
)


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        unique_entities,
        file,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# SAVE REMOVED FILE
# ============================================================

with open(
    REMOVED_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        removed_entities,
        file,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("NORMALIZATION COMPLETED")
print("=" * 70)

print(
    "Input entities:",
    len(entities)
)

print(
    "Final entities:",
    len(unique_entities)
)

print(
    "Removed entities:",
    len(removed_entities)
)

print(
    "Final file:",
    OUTPUT_FILE
)

print(
    "Removed file:",
    REMOVED_FILE
)

print("=" * 70)