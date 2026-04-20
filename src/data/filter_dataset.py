import pandas as pd

INPUT = "data/interim/train_with_meta.csv"
OUTPUT = "data/interim/train_with_meta_filtered.csv"
MIN_SAMPLES = 20

df = pd.read_csv(INPUT)

counts = df["label"].value_counts()
valid_labels = counts[counts >= MIN_SAMPLES].index

filtered_df = df[df["label"].isin(valid_labels)].copy()

filtered_df.to_csv(OUTPUT, index=False)

print("Original samples:", len(df))
print("Filtered samples:", len(filtered_df))
print("Remaining classes:", filtered_df["label"].nunique())
print(filtered_df["label"].value_counts().head(10))