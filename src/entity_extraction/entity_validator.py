import json
import os


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/entities/entities.json"

OUTPUT_FILE = "data/processed/entities/entities_validated.json"


# ============================================================
# MINIMUM CONFIDENCE
# ============================================================

MIN_GLiner_SCORE = 0.50


# ============================================================
# GENERIC WORDS THAT ARE NOT ACTUAL PERSON NAMES
# ============================================================

INVALID_PERSON_ENTITIES = {
    "director",
    "buyer",
    "bidder",
    "beneficiary",
    "seller",
    "manufacturer",
    "supplier",
    "contractor",
    "auditor",
    "employee",
    "officer",
    "authority",
    "agency",
    "user",
    "vendor",
    "customer"
}


# ============================================================
# GENERIC WORDS THAT ARE NOT ORGANIZATIONS
# ============================================================

INVALID_ORGANIZATION_ENTITIES = {
    "buyer",
    "bidder",
    "seller",
    "supplier",
    "manufacturer",
    "contractor",
    "authority",
    "agency",
    "organization"
}


# ============================================================
# GENERIC WORDS THAT ARE NOT MINISTRIES
# ============================================================

INVALID_MINISTRY_ENTITIES = {
    "ministry",
    "nodal ministry",
    "concerned ministry",
    "relevant ministry"
}


# ============================================================
# GENERIC WORDS THAT ARE NOT DEPARTMENTS
# ============================================================

INVALID_DEPARTMENT_ENTITIES = {
    "department",
    "concerned department",
    "relevant department"
}


# ============================================================
# LOAD RAW ENTITIES
# ============================================================

print("=" * 70)
print("ENTITY VALIDATION")
print("=" * 70)

print("\nLoading:", INPUT_FILE)


with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    entities = json.load(file)


print("Raw entities:", len(entities))


# ============================================================
# STORAGE
# ============================================================

validated_entities = []

removed_entities = []

seen_entities = set()


# ============================================================
# VALIDATE EACH ENTITY
# ============================================================

for entity in entities:

    text = entity.get("text", "").strip()

    label = entity.get("label", "").strip()

    score = entity.get("score", 0)

    source = entity.get("source", "")


    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if not text:

        removed_entities.append({
            "entity": entity,
            "reason": "empty text"
        })

        continue


    if not label:

        removed_entities.append({
            "entity": entity,
            "reason": "empty label"
        })

        continue


    # --------------------------------------------------------
    # GLiNER confidence filtering
    #
    # Field entities have score = 1.0
    # GLiNER entities must satisfy minimum confidence.
    # --------------------------------------------------------

    if source == "gliner":

        if score < MIN_GLiner_SCORE:

            removed_entities.append({
                "entity": entity,
                "reason": "low confidence"
            })

            continue


    # --------------------------------------------------------
    # Normalize text for comparisons
    # --------------------------------------------------------

    normalized_text = text.lower().strip()


    # ========================================================
    # PERSON VALIDATION
    # ========================================================

    if label == "person":

        if normalized_text in INVALID_PERSON_ENTITIES:

            removed_entities.append({
                "entity": entity,
                "reason": "generic role, not person"
            })

            continue


    # ========================================================
    # ORGANIZATION VALIDATION
    # ========================================================

    if label == "organization":

        if normalized_text in INVALID_ORGANIZATION_ENTITIES:

            removed_entities.append({
                "entity": entity,
                "reason": "generic organization word"
            })

            continue


    # ========================================================
    # GOVERNMENT MINISTRY VALIDATION
    # ========================================================

    if label == "government ministry":

        if normalized_text in INVALID_MINISTRY_ENTITIES:

            removed_entities.append({
                "entity": entity,
                "reason": "generic ministry phrase"
            })

            continue


    # ========================================================
    # GOVERNMENT DEPARTMENT VALIDATION
    # ========================================================

    if label == "government department":

        if normalized_text in INVALID_DEPARTMENT_ENTITIES:

            removed_entities.append({
                "entity": entity,
                "reason": "generic department phrase"
            })

            continue


    # ========================================================
    # REMOVE VERY SHORT GLINER PREDICTIONS
    # ========================================================

    if source == "gliner":

        # Single-character predictions are almost always noise.
        if len(normalized_text) <= 1:

            removed_entities.append({
                "entity": entity,
                "reason": "too short"
            })

            continue


    # ========================================================
    # DUPLICATE DETECTION
    # ========================================================

    duplicate_key = (
        entity.get("tender_id"),
        entity.get("section_id"),
        entity.get("page_no"),
        normalized_text,
        label
    )


    if duplicate_key in seen_entities:

        removed_entities.append({
            "entity": entity,
            "reason": "duplicate"
        })

        continue


    seen_entities.add(duplicate_key)


    # ========================================================
    # ENTITY IS VALID
    # ========================================================

    validated_entities.append(entity)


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
# SAVE VALIDATED ENTITIES
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        validated_entities,
        file,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# SAVE REMOVED ENTITIES FOR DEBUGGING
# ============================================================

REMOVED_FILE = (
    "data/processed/entities/"
    "removed_entities.json"
)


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
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION COMPLETED")
print("=" * 70)

print(
    "Raw entities:",
    len(entities)
)

print(
    "Valid entities:",
    len(validated_entities)
)

print(
    "Removed entities:",
    len(removed_entities)
)

print(
    "Validated output:",
    OUTPUT_FILE
)

print(
    "Removed entities:",
    REMOVED_FILE
)

print("=" * 70)