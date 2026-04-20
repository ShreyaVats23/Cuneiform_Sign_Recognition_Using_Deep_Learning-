import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/interim/train_filtered.csv")

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

train_df.to_csv("data/interim/train_final.csv", index=False)
val_df.to_csv("data/interim/val.csv", index=False)

print("Train:", len(train_df))
print("Val:", len(val_df))