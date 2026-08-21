import json
from collections import Counter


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
# STORE FIELD KEYS
# ============================================================

field_keys = Counter()


# ============================================================
# GO THROUGH ALL TENDERS
# ============================================================

for tender in data["tenders"]:

    for section in tender["sections"]:

        for item in section["content"]:

            # Check whether this is a field
            if item.get("type") == "field":

                key = item.get("key")

                if key:
                    field_keys[key] += 1


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FIELD KEYS FOUND IN sections.json")
print("=" * 70)


for key, count in field_keys.most_common():

    print(f"{key}  -->  {count}")


print("\n" + "=" * 70)
print("TOTAL UNIQUE FIELD KEYS:", len(field_keys))
print("=" * 70)