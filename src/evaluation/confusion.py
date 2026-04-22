from sklearn.metrics import confusion_matrix
import numpy as np

def top_confused_pairs(results, reranked, idx_to_label, n=10):
    true_labels  = [r["true"] for r in results]
    base_preds   = [r["topk_indices"][0] for r in results]
    re_preds     = [r["pred"] for r in reranked]

    print("=== Top confused pairs (baseline) ===")
    cm = confusion_matrix(true_labels, base_preds)
    np.fill_diagonal(cm, 0)
    flat = cm.flatten()
    top_idx = flat.argsort()[-n:][::-1]
    n_classes = cm.shape[0]
    for idx in top_idx:
        i, j = divmod(idx, n_classes)
        if cm[i,j] > 0:
            print(f"  True={idx_to_label.get(i,i)} → Pred={idx_to_label.get(j,j)}: {cm[i,j]}")

    fixed = sum(1 for t,b,r in zip(true_labels, base_preds, re_preds)
                if b != t and r == t)
    broken = sum(1 for t,b,r in zip(true_labels, base_preds, re_preds)
                 if b == t and r != t)
    print(f"\nReranking fixed {fixed}, broke {broken} predictions")