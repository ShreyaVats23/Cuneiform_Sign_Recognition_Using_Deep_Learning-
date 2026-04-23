import torch
from torch.utils.data import DataLoader

from src.data.dataset import CuneiformDataset
from src.data.transforms import get_val_transforms
from src.models.resnet import get_resnet18

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def get_topk_predictions(model, dataset, k=5):
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)

    model.eval()
    results = []

    with torch.no_grad():
        start_idx = 0
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)

            probs = torch.softmax(outputs, dim=1)
            topk_probs, topk_indices = torch.topk(probs, k=k, dim=1)

            batch_size = images.size(0)

            for i in range(batch_size):
                row = dataset.df.iloc[start_idx + i]

                # Support both old CDLI columns and new Lewenstein columns
                group_id  = row.get("group_id",  row.get("tablet_id", "unknown"))
                ann_idx   = row.get("ann_idx",   start_idx + i)
                tablet_id = row.get("tablet_id", row.get("tablet_CDLI", "unknown"))

                results.append({
                    "true":          labels[i].item(),
                    "topk_indices":  topk_indices[i].cpu().tolist(),
                    "topk_probs":    topk_probs[i].cpu().tolist(),
                    "tablet_id":     tablet_id,
                    "ann_idx":       ann_idx,
                    "group_id":      group_id,
                    "image_path":    row["image_path"],
                })

            start_idx += batch_size

    return results