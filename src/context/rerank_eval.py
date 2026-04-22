import json
import os
import torch

from src.data.dataset import CuneiformDataset
from src.data.transforms import get_val_transforms
from src.models.resnet import get_resnet18
from src.evaluation.predict_topk import get_topk_predictions
from src.context.beam_search import beam_search_sequence
from src.evaluation.confusion import top_confused_pairs

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


if __name__ == "__main__":
    # --- load language models ---
    with open("data/interim/bigram_probs.json", "r") as f:
        bigram_probs = json.load(f)

    trigram_probs = None
    if os.path.exists("data/interim/trigram_probs.json"):
        with open("data/interim/trigram_probs.json", "r") as f:
            trigram_probs = json.load(f)
        print("Trigram model loaded.")
    else:
        print("No trigram model found — using bigram only.")

    # --- load dataset ---
    train_probe = CuneiformDataset(
        csv_file="data/interim/train_grouped.csv",
        transform=None
    )
    label_to_idx = train_probe.label_to_idx
    idx_to_label = {v: k for k, v in label_to_idx.items()}

    dataset = CuneiformDataset(
        csv_file="data/interim/val_grouped.csv",
        transform=get_val_transforms(),
        label_to_idx=label_to_idx
    )

    # --- load model ---
    model = get_resnet18(num_classes=len(label_to_idx))
    model.load_state_dict(torch.load("models/resnet18_best.pth", map_location=DEVICE))
    model.to(DEVICE)

    # --- get top-k predictions ---
    results = get_topk_predictions(model, dataset, k=5)

    # --- baseline accuracy ---
    baseline_correct = sum(1 for r in results if r["true"] == r["topk_indices"][0])
    baseline_acc = baseline_correct / len(results)

    top3_correct = sum(1 for r in results if r["true"] in r["topk_indices"][:3])
    top5_correct = sum(1 for r in results if r["true"] in r["topk_indices"][:5])

    print(f"\nBaseline Top-1 Accuracy: {baseline_acc:.4f}")
    print(f"Baseline Top-3 Accuracy: {top3_correct / len(results):.4f}")
    print(f"Baseline Top-5 Accuracy: {top5_correct / len(results):.4f}")

    # --- beam search reranking ---
    reranked = beam_search_sequence(
        results,
        bigram_probs,
        trigram_probs=trigram_probs,
        beam_width=3
    )

    reranked_correct = sum(1 for r in reranked if r["true"] == r["pred"])
    reranked_acc = reranked_correct / len(reranked)
    print(f"\nReranked Accuracy (beam search): {reranked_acc:.4f}")
    print(f"Delta vs baseline:               {reranked_acc - baseline_acc:+.4f}")

    # --- recovery metric ---
    top5_not_top1 = [r for r in results
                     if r["true"] != r["topk_indices"][0]
                     and r["true"] in r["topk_indices"][:5]]

    top5_set = {(r["group_id"], r["ann_idx"]) for r in top5_not_top1}

    recovered = sum(1 for r in reranked
                    if (r["group_id"], r["ann_idx"]) in top5_set
                    and r["true"] == r["pred"])

    print(f"\nTop-5-but-not-top-1 cases: {len(top5_not_top1)}")
    print(f"Recovered by reranking:    {recovered}")
    if top5_not_top1:
        print(f"Recovery rate:             {recovered / len(top5_not_top1):.2%}")

    # --- confusion analysis ---
    print()
    top_confused_pairs(results, reranked, idx_to_label, n=10)