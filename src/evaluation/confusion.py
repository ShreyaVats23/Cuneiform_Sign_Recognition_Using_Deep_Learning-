from sklearn.metrics import confusion_matrix
import numpy as np


def top_confused_pairs(results, reranked, idx_to_label, n=10):
    """
    Print the top-n most confused sign pairs from the baseline model,
    then report how many predictions reranking fixed vs broke.

    Uses idx_to_label to show actual sign names instead of raw indices.
    """
    true_labels = [r["true"] for r in results]
    base_preds  = [r["topk_indices"][0] for r in results]
    re_preds    = [r["pred"] for r in reranked]

    cm = confusion_matrix(true_labels, base_preds)
    np.fill_diagonal(cm, 0)
    flat    = cm.flatten()
    top_idx = flat.argsort()[-n:][::-1]
    n_classes = cm.shape[0]

    print("=== Top confused sign pairs (baseline) ===")
    print(f"  {'True Sign':<20} {'Predicted As':<20} {'Count':>5}")
    print(f"  {'-'*20} {'-'*20} {'-'*5}")
    for idx in top_idx:
        i, j = divmod(idx, n_classes)
        if cm[i, j] > 0:
            true_name = idx_to_label.get(i, f"idx_{i}")
            pred_name = idx_to_label.get(j, f"idx_{j}")
            print(f"  {true_name:<20} {pred_name:<20} {cm[i,j]:>5}")

    fixed  = sum(1 for t, b, r in zip(true_labels, base_preds, re_preds)
                 if b != t and r == t)
    broken = sum(1 for t, b, r in zip(true_labels, base_preds, re_preds)
                 if b == t and r != t)
    net    = fixed - broken

    print(f"\n=== Reranking impact ===")
    print(f"  Predictions fixed  (wrong → right): {fixed}")
    print(f"  Predictions broken (right → wrong):  {broken}")
    print(f"  Net change:                          {net:+d}")