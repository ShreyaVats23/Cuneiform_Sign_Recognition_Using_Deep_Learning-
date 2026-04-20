import os
import ast
import pandas as pd
from PIL import Image

ANNOTATION_FILE = "cuneiform-sign-detection-dataset/annotations/bbox_annotations_train_full.csv"
IMAGE_DIR = "data/raw/images"
OUTPUT_IMAGE_DIR = "data/processed/crops"
OUTPUT_CSV = "data/interim/train_with_meta.csv"

os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
os.makedirs("data/interim", exist_ok=True)

df = pd.read_csv(ANNOTATION_FILE).reset_index(drop=True)

rows = []

for ann_idx, row in df.iterrows():
    tablet_id = row["tablet_CDLI"]
    segm_idx = row["segm_idx"]
    label = int(row["train_label"])

    if label == 0:
        continue

    image_path_jpg = os.path.join(IMAGE_DIR, f"{tablet_id}.jpg")
    image_path_png = os.path.join(IMAGE_DIR, f"{tablet_id}.png")
    image_path_tif = os.path.join(IMAGE_DIR, f"{tablet_id}.tif")

    image_path = None
    for p in [image_path_jpg, image_path_png, image_path_tif]:
        if os.path.exists(p):
            image_path = p
            break

    if image_path is None:
        continue

    try:
        bbox = ast.literal_eval(row["bbox"])
    except Exception:
        continue

    if len(bbox) != 4:
        continue

    x1, y1, x2, y2 = map(int, bbox)
    x_center = (x1 + x2) / 2
    y_center = (y1 + y2) / 2

    try:
        img = Image.open(image_path).convert("RGB")
        crop = img.crop((x1, y1, x2, y2))
    except Exception:
        continue

    crop_filename = f"{tablet_id}_{segm_idx}_{ann_idx}.jpg"
    crop_path = os.path.join(OUTPUT_IMAGE_DIR, crop_filename)
    crop.save(crop_path)

    rows.append({
        "image_path": crop_path,
        "label": label,
        "tablet_CDLI": tablet_id,
        "segm_idx": segm_idx,
        "ann_idx": ann_idx,
        "group_id": f"{tablet_id}__{segm_idx}",
        "x_center": x_center,
        "y_center": y_center,
    })

out_df = pd.DataFrame(rows)
out_df.to_csv(OUTPUT_CSV, index=False)

print(f"Generated {len(out_df)} cropped samples with metadata")
print(out_df.head())