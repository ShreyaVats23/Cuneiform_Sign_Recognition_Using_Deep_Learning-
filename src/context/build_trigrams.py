import json
from collections import defaultdict
import pandas as pd

TRAIN_CSV = "data/interim/train_grouped.csv"
OUT_JSON = "data/interim/trigram_probs.json"

df = pd.read_csv(TRAIN_CSV)

# Sort to preserve within-group reading order (top-to-bottom, left-to-right)
df = df.sort_values(["group_id", "y_center", "x_center"]).reset_index(drop=True)

trigram_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

for group_id, group in df.groupby("group_id"):
    labels = group["label"].tolist()
    for i in range(2, len(labels)):
        prev2 = str(labels[i - 2])
        prev1 = str(labels[i - 1])
        curr  = str(labels[i])
        trigram_counts[prev2][prev1][curr] += 1

# Normalise counts → probabilities
trigram_probs = {}

for prev2, prev1_dict in trigram_counts.items():
    trigram_probs[prev2] = {}
    for prev1, curr_dict in prev1_dict.items():
        total = sum(curr_dict.values())
        trigram_probs[prev2][prev1] = {
            curr: count / total
            for curr, count in curr_dict.items()
        }

with open(OUT_JSON, "w") as f:
    json.dump(trigram_probs, f, indent=2)

print(f"Saved trigram model to {OUT_JSON}")
print(f"Unique (prev2, prev1) contexts: {sum(len(v) for v in trigram_probs.values())}")