import os
import pandas as pd
import requests
from tqdm import tqdm

ANNOTATION_FILE = "cuneiform-sign-detection-dataset/annotations/bbox_annotations_train_full.csv"
OUTPUT_DIR = "data/raw/images"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(ANNOTATION_FILE)

COLUMN_NAME = "tablet_CDLI"

tablet_ids = df[COLUMN_NAME].dropna().unique()

print(f"Total tablets: {len(tablet_ids)}")

# 🔥 LIMIT for now (very important)
tablet_ids = tablet_ids[:100]

def download_image(cdli_id):
    url = f"https://cdli.earth/dl/photo/{cdli_id}.jpg"
    save_path = os.path.join(OUTPUT_DIR, f"{cdli_id}.jpg")

    if os.path.exists(save_path):
        return

    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            with open(save_path, "wb") as f:
                f.write(r.content)
        else:
            print(f"Failed: {cdli_id}")
    except Exception as e:
        print(f"Error: {cdli_id}, {e}")

for tid in tqdm(tablet_ids):
    download_image(tid)