import torch
from torch.utils.data import DataLoader

from src.data.dataset import CuneiformDataset
from src.data.transforms import get_transforms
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
                results.append({
                    "true": labels[i].item(),
                    "topk_indices": topk_indices[i].cpu().tolist(),
                    "topk_probs": topk_probs[i].cpu().tolist(),
                    "tablet_CDLI": row["tablet_CDLI"],
                    "segm_idx": row["segm_idx"],
                    "ann_idx": row["ann_idx"],
                    "group_id": row["group_id"],
                    "image_path": row["image_path"],
                })

            start_idx += batch_size

    return results


if __name__ == "__main__":
    train_probe = CuneiformDataset(
        csv_file="data/interim/train_grouped.csv",
        transform=None
    )
    label_to_idx = train_probe.label_to_idx

    dataset = CuneiformDataset(
        csv_file="data/interim/val_grouped.csv",
        transform=get_transforms(),
        label_to_idx=label_to_idx
    )

    model = get_resnet18(num_classes=len(label_to_idx))
    model.load_state_dict(torch.load("models/resnet18_grouped_epoch10.pth", map_location=DEVICE))
    model.to(DEVICE)

    results = get_topk_predictions(model, dataset, k=5)

    top1 = 0
    top3 = 0
    top5 = 0

    for r in results:
        true = r["true"]
        preds = r["topk_indices"]

        if true == preds[0]:
            top1 += 1
        if true in preds[:3]:
            top3 += 1
        if true in preds[:5]:
            top5 += 1

    total = len(results)

    print(f"Top-1 Accuracy: {top1 / total:.4f}")
    print(f"Top-3 Accuracy: {top3 / total:.4f}")
    print(f"Top-5 Accuracy: {top5 / total:.4f}")