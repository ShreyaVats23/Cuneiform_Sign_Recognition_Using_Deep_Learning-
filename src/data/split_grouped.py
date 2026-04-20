import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

INPUT = "data/interim/train_with_meta_filtered.csv"
TRAIN_OUT = "data/interim/train_grouped.csv"
VAL_OUT = "data/interim/val_grouped.csv"

df = pd.read_csv(INPUT)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(gss.split(df, y=df["label"], groups=df["group_id"]))

train_df = df.iloc[train_idx].copy()
val_df = df.iloc[val_idx].copy()

# 🔥 CRITICAL FIX: keep only labels seen in train
train_labels = set(train_df["label"].unique())
val_df = val_df[val_df["label"].isin(train_labels)].copy()

train_df.to_csv(TRAIN_OUT, index=False)
val_df.to_csv(VAL_OUT, index=False)

print("Train:", len(train_df))
print("Val:", len(val_df))
print("Train classes:", train_df["label"].nunique())
print("Val classes:", val_df["label"].nunique())
print("Overlap groups:", len(set(train_df["group_id"]).intersection(set(val_df["group_id"]))))