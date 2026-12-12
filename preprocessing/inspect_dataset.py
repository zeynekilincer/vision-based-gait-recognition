#!/usr/bin/env python3
import csv
from pathlib import Path
from collections import Counter
import sys

root = Path(sys.argv[1]).expanduser().resolve()
if not root.is_dir():
    raise SystemExit(f"Dataset directory not found: {root}")
# Dataset location
#root = Path.home() / "Downloads/CMPE Machine Intelligence/project/CCGR-MINI"

# Find silhouette files
files = sorted(root.rglob("*-sil.pkl"))

rows = []

for file in files:
    relative = file.relative_to(root)
    parts = relative.parts

    if len(parts) < 4 or not parts[0].isdigit():
        continue

    subject = parts[0]
    condition = parts[1]
    recording = "/".join(parts[2:-1])

    rows.append([subject, condition, recording, str(file)])

# Save dataset information
with open("dataset_inventory.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["subject", "condition", "recording", "path"])
    writer.writerows(rows)

# Calculate statistics
subjects = Counter(row[0] for row in rows)
conditions = Counter(row[1] for row in rows)

print("Total recordings:", len(rows))
print("Total subjects:", len(subjects))
print("Total conditions:", len(conditions))

if subjects:
    counts = sorted(subjects.values())
    print("Min recordings per subject:", counts[0])
    print("Median recordings per subject:", counts[len(counts) // 2])
    print("Max recordings per subject:", counts[-1])

print("\nMost common conditions:")
for condition, count in conditions.most_common(15):
    print(condition, count)

print("\nSaved: dataset_inventory.csv")
