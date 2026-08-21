import json


# ============================================================
# INPUT FILE
# ============================================================

INPUT_FILE = "data/processed/sections/sections.json"


# ============================================================
# LOAD JSON
# ============================================================

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    data = json.load(file)


# ============================================================
# FIND ALL FIELD OBJECTS
# ============================================================

print("\n" + "=" * 80)
print("ALL STRUCTURED FIELDS")
print("=" * 80)


field_count = 0


for tender in data["tenders"]:

    for section in tender["sections"]:

        for item in section["content"]:

            if item.get("type") != "field":
                continue


            field_count += 1


            print("\n" + "-" * 80)

            print("Tender ID:")
            print(tender.get("tender_id"))

            print("\nBid Number:")
            print(tender.get("bid_number"))

            print("\nSection ID:")
            print(section.get("section_id"))

            print("\nSection Title:")
            print(section.get("title"))

            print("\nPage Number:")
            print(item.get("page_no"))

            print("\nField Type:")
            print(item.get("type"))

            print("\nField Key:")
            print(item.get("key"))

            print("\nField Value:")
            print(item.get("value"))

            print("\nFull Text:")
            print(item.get("text"))


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("FIELD INSPECTION COMPLETED")
print("=" * 80)

print("Total field objects:", field_count)

print("=" * 80)