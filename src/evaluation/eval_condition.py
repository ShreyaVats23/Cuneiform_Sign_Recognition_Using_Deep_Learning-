"""
eval_condition.py — evaluates ResNet-18 on a single imaging condition.

Usage:
    python3 -m src.evaluation.eval_condition --condition colora
    python3 -m src.evaluation.eval_condition --condition sketchb

Prints Top-1, Top-3, Top-5 accuracy and top confused sign pairs.
"""

import argparse
import torch

from src.data.dataset import CuneiformDataset
from src.data.transforms import get_val_transforms
from src.models.resnet import get_resnet18
from src.evaluation.predict_topk import get_topk_predictions
from src.evaluation.confusion import top_confused_pairs

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition", choices=["colora", "sketchb"], required=True,
        help="Imaging condition to evaluate"
    )
    args = parser.parse_args()

    TRAIN_CSV  = f"data/interim/train_{args.condition}.csv"
    VAL_CSV    = f"data/interim/val_{args.condition}.csv"
    MODEL_PATH = f"models/resnet18_best_{args.condition}.pth"

    print(f"\n{'='*55}")
    print(f"  Condition: {args.condition.upper()}")
    print(f"{'='*55}")

    # --- dataset ---
    train_probe  = CuneiformDataset(csv_file=TRAIN_CSV, transform=None)
    label_to_idx = train_probe.label_to_idx
    idx_to_label = {v: k for k, v in label_to_idx.items()}

    dataset = CuneiformDataset(
        csv_file=VAL_CSV,
        transform=get_val_transforms(),
        label_to_idx=label_to_idx,
    )

    # --- model ---
    model = get_resnet18(num_classes=len(label_to_idx))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)

    # --- predictions ---
    results = get_topk_predictions(model, dataset, k=5)

    total            = len(results)
    top1_correct     = sum(1 for r in results if r["true"] == r["topk_indices"][0])
    top3_correct     = sum(1 for r in results if r["true"] in r["topk_indices"][:3])
    top5_correct     = sum(1 for r in results if r["true"] in r["topk_indices"][:5])

    print(f"\n  Samples evaluated: {total}")
    print(f"  Classes:           {len(label_to_idx)}")
    print(f"\n  Top-1 Accuracy:    {top1_correct / total:.4f}  ({top1_correct}/{total})")
    print(f"  Top-3 Accuracy:    {top3_correct / total:.4f}  ({top3_correct}/{total})")
    print(f"  Top-5 Accuracy:    {top5_correct / total:.4f}  ({top5_correct}/{total})")

    # --- confusion analysis ---
    print()
    # Pass empty list for reranked since we're not reranking in Option B
    dummy_reranked = [{"true": r["true"], "pred": r["topk_indices"][0],
                       "group_id": r["group_id"], "ann_idx": r["ann_idx"]}
                      for r in results]
    top_confused_pairs(results, dummy_reranked, idx_to_label, n=10)

    print(f"\n  NOTE: Single-run evaluation, no confidence intervals.")
    print(f"  Results valid for comparison against Verwimp et al. 2025")
    print(f"  under equivalent ColorA/SketchB imaging conditions.")