"""
prepare_splits_lewenstein.py

Builds train_with_meta.csv from the Lewenstein 2026 sign_crops directory.

Directory structure expected:
    sign_crops/
        <label>/
            <tablet>_<side>_<hash>_ColorA.jpg
            <tablet>_<side>_<hash>_SketchB.jpg
            ...

Produces one row per image with columns:
    image_path, label, tablet_id, imaging, group_id

imaging column = "ColorA" or "SketchB" — allows filtering by condition.
group_id       = tablet_id (signs from same tablet stay together for n-gram ordering).
"""

import os
import pandas as pd

SIGN_CROPS_DIR = "sign_crops"
OUTPUT_CSV     = "data/interim/train_with_meta_lewenstein.csv"

os.makedirs("data/interim", exist_ok=True)

rows = []

for label in sorted(os.listdir(SIGN_CROPS_DIR)):
    label_dir = os.path.join(SIGN_CROPS_DIR, label)

    if not os.path.isdir(label_dir):
        continue

    for fname in os.listdir(label_dir):
        if not fname.endswith(".jpg"):
            continue

        # Filename format: TABLET_SIDE_HASH_IMAGING.jpg
        # e.g. CUNES51-01-89_back_983b4c00af2f_ColorA.jpg
        parts = fname.replace(".jpg", "").rsplit("_", 1)
        if len(parts) != 2:
            continue

        prefix, imaging = parts  # e.g. "CUNES51-01-89_back_983b4c00af2f", "ColorA"

        if imaging not in ("ColorA", "SketchB"):
            continue

        # tablet_id = everything before the last two underscores (side + hash)
        prefix_parts = prefix.rsplit("_", 2)
        tablet_id = prefix_parts[0] if len(prefix_parts) == 3 else prefix

        image_path = os.path.join(label_dir, fname)

        rows.append({
            "image_path": image_path,
            "label":      label,
            "tablet_id":  tablet_id,
            "imaging":    imaging,
            "group_id":   tablet_id,   # signs from same tablet = one sequence
        })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)

print(f"Total images found:   {len(df)}")
print(f"ColorA:               {(df['imaging'] == 'ColorA').sum()}")
print(f"SketchB:              {(df['imaging'] == 'SketchB').sum()}")
print(f"Unique labels:        {df['label'].nunique()}")
print(f"Unique tablets:       {df['tablet_id'].nunique()}")
print(f"\nSaved to {OUTPUT_CSV}")
print(df.head())