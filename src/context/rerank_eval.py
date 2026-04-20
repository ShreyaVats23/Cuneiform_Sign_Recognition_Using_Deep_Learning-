import json
import torch

from src.data.dataset import CuneiformDataset
from src.data.transforms import get_transforms
from src.models.resnet import get_resnet18
from src.evaluation.predict_topk import get_topk_predictions
from src.context.beam_search import beam_search_sequence

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def rerank_sequence(results, bigram_probs, alpha=0.8, beta=0.2):
    reranked = []

    # sort by sequence
    results = sorted(results, key=lambda x: (x["group_id"], x["ann_idx"]))

    prev_pred = None
    prev_group = None

    for r in results:
        group = r["group_id"]
        candidates = r["topk_indices"]
        probs = r["topk_probs"]

        if group != prev_group:
            prev_pred = None

        scored = []
        for cand, p in zip(candidates, probs):
            if prev_pred is None:
                context_score = 1.0
            else:
                context_score = bigram_probs.get(str(prev_pred), {}).get(str(cand), 1e-6)

            final_score = alpha * p + beta * context_score
            scored.append((cand, final_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        best = scored[0][0]

        reranked.append({
            "true": r["true"],
            "pred": best,
            "group_id": group,
            "ann_idx": r["ann_idx"]
        })

        prev_pred = best
        prev_group = group

    return reranked


if __name__ == "__main__":
    with open("data/interim/bigram_probs.json", "r") as f:
        bigram_probs = json.load(f)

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

    baseline_correct = sum(1 for r in results if r["true"] == r["topk_indices"][0])
    baseline_acc = baseline_correct / len(results)

    # reranked = rerank_sequence(results, bigram_probs, alpha=0.3, beta=0.7)
    reranked = beam_search_sequence(results, bigram_probs, beam_width=3)
    reranked_correct = sum(1 for r in reranked if r["true"] == r["pred"])
    reranked_acc = reranked_correct / len(reranked)

    print(f"Baseline Top-1 Accuracy: {baseline_acc:.4f}")
    print(f"Reranked Accuracy:       {reranked_acc:.4f}")