import json
from collections import defaultdict
import pandas as pd

TRAIN_CSV = "data/interim/train_grouped.csv"
OUT_JSON = "data/interim/bigram_probs.json"

df = pd.read_csv(TRAIN_CSV)

# Sort to preserve within-group order
df = df.sort_values(["group_id", "y_center", "x_center"]).reset_index(drop=True)

bigram_counts = defaultdict(lambda: defaultdict(int))

for group_id, group in df.groupby("group_id"):
    labels = group["label"].tolist()
    for i in range(1, len(labels)):
        prev_label = str(labels[i - 1])
        curr_label = str(labels[i])
        bigram_counts[prev_label][curr_label] += 1

bigram_probs = {}

for prev_label, currs in bigram_counts.items():
    total = sum(currs.values())
    bigram_probs[prev_label] = {
        curr_label: count / total
        for curr_label, count in currs.items()
    }

with open(OUT_JSON, "w") as f:
    json.dump(bigram_probs, f, indent=2)

print(f"Saved bigram model to {OUT_JSON}")
print(f"Contexts learned for {len(bigram_probs)} previous labels")