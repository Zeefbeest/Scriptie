from datetime import datetime
import json
import math
import pprint

with open("data/solutions.json", encoding="utf-8") as f:
    raw = json.load(f)

print("Top-level keys:", raw[0].keys())
print("Total entries:", len(raw))

if isinstance(raw, list):
    filtered_data = [
        entry
        for entry in raw
        if entry.get("year") in [2020, 2021]
        and entry.get("day", 0) <= 15
    ]

with open("data/solutions_filtered.json", "w", encoding="utf-8") as file:
    json.dump(filtered_data, file, indent=4)

print(
    f"Success! Filtered data written to data/solutions_filtered.json. Total entries: {len(filtered_data)}"
)

groups = {}
for entry in filtered_data:
    year = entry.get("year")
    day = entry.get("day")
    group_key = (year, day)

    if group_key not in groups:
        groups[group_key] = []
    groups[group_key].append(entry)

solutions_positive = []
solutions_negative = []

# --- STEP 3: Process each group individually ---
for (year, day), group_entries in groups.items():

    # Sort the group by score from highest to lowest for File 1
    sorted_group = sorted(
        group_entries, key=lambda x: x.get("score", 0), reverse=True
    )

    # Calculate top quartile cutoff (top 25%)
    # math.ceil ensures we include enough entries if the count doesn't divide perfectly by 4
    cutoff_index = math.ceil(len(sorted_group) * 0.25)
    top_quartile_entries = sorted_group[:cutoff_index]
    valid_positive_entries = [
        entry for entry in top_quartile_entries if entry.get("score", 0) >= 3
    ]
    solutions_positive.extend(valid_positive_entries)

    # --- STEP 4: Filter for solutions_negative ---
    for entry in group_entries:
        score = entry.get("score", 0)

        # Condition 1: Score no higher than 2
        if score > 2:
            continue

        # Condition 2: Posted on the same calendar day as the puzzle day
        # ISO string format example: "2020-12-07T16:23:38.000Z"
        created_utc_str = entry.get("created_utc")
        if not created_utc_str:
            continue

        try:
            # Extract just the year, month, and day from the timestamp
            date_obj = datetime.fromisoformat(
                created_utc_str.replace("Z", "+00:00")
            ).date()

            # Advent of Code always takes place in December
            if date_obj.month == 12 and date_obj.day == day:
                solutions_negative.append(entry)
        except ValueError:
            # Handles any formatting anomalies gracefully
            continue

# --- STEP 5: Save both files ---
with open("data/solutions_positive.json", "w", encoding="utf-8") as file:
    json.dump(solutions_positive, file, indent=4)

with open("data/solutions_negative.json", "w", encoding="utf-8") as file:
    json.dump(solutions_negative, file, indent=4)

print(
    f"Success! Positive entries: {len(solutions_positive)}, Negative entries: {len(solutions_negative)}"
)

with open("data/solutions_positive.json", encoding="utf-8") as f:
    positives = json.load(f)

with open("data/solutions_negative.json", encoding="utf-8") as f:
    negatives = json.load(f)

with open("data/gold_standard.json", encoding="utf-8") as f:
    gold = json.load(f)

print(f"Positive: {len(positives)}")
print(f"Negative: {len(negatives)}")
print(f"Gold standard: {len(gold)}")

print("\nGold standard first entry:")
pprint.pprint(gold[0])