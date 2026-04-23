"""
filter_and_split_lewenstein.py

Takes train_with_meta_lewenstein.csv and produces four CSVs:
    train_colora.csv   / val_colora.csv
    train_sketcha.csv  / val_sketchb.csv

Each pair is filtered to labels with >= MIN_SAMPLES images
and split group-aware (no tablet appears in both train and val).

Run after prepare_splits_lewenstein.py.
"""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

INPUT      = "data/interim/train_with_meta_lewenstein.csv"
MIN_SAMPLES = 20
TEST_SIZE   = 0.2
RANDOM_STATE = 42

df = pd.read_csv(INPUT)


def filter_and_split(df_condition, condition_name):
    # Remove rare classes
    counts        = df_condition["label"].value_counts()
    valid_labels  = counts[counts >= MIN_SAMPLES].index
    df_filtered   = df_condition[df_condition["label"].isin(valid_labels)].copy()

    print(f"\n[{condition_name}]")
    print(f"  After filtering (>={MIN_SAMPLES} samples): {len(df_filtered)} images, "
          f"{df_filtered['label'].nunique()} classes")

    # Group-aware split — keep tablet signs together
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, val_idx = next(
        gss.split(df_filtered, y=df_filtered["label"], groups=df_filtered["group_id"])
    )

    train_df = df_filtered.iloc[train_idx].copy()
    val_df   = df_filtered.iloc[val_idx].copy()

    # Keep only labels seen in train
    train_labels = set(train_df["label"].unique())
    val_df       = val_df[val_df["label"].isin(train_labels)].copy()

    tag = condition_name.lower()
    train_path = f"data/interim/train_{tag}.csv"
    val_path   = f"data/interim/val_{tag}.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)

    print(f"  Train: {len(train_df)}, Val: {len(val_df)}")
    print(f"  Train classes: {train_df['label'].nunique()}, "
          f"Val classes: {val_df['label'].nunique()}")
    overlap = len(set(train_df["group_id"]).intersection(set(val_df["group_id"])))
    print(f"  Group overlap (should be 0): {overlap}")
    print(f"  Saved: {train_path}, {val_path}")

    return train_df, val_df


filter_and_split(df[df["imaging"] == "ColorA"], "ColorA")
filter_and_split(df[df["imaging"] == "SketchB"], "SketchB")