import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class CuneiformDataset(Dataset):
    def __init__(self, csv_file, transform=None, label_to_idx=None):
        self.df = pd.read_csv(csv_file).reset_index(drop=True)
        self.transform = transform

        if label_to_idx is None:
            labels = sorted(self.df["label"].unique())
            self.label_to_idx = {label: idx for idx, label in enumerate(labels)}
        else:
            self.label_to_idx = label_to_idx

        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = row["image_path"]
        label = row["label"]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label_idx = self.label_to_idx[label]

        return image, label_idx