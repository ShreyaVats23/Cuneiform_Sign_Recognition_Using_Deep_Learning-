def rerank_with_context(topk_results, bigram_probs):
    reranked = []
    prev_label = None
    prev_group = None

    for entry in topk_results:
        group = entry["group_id"]
        if group != prev_group:
            prev_label = None
            prev_group = group

        candidates = entry["topk_indices"]
        probs = entry["topk_probs"]
        scores = []

        for c, p in zip(candidates, probs):
            if prev_label is None:
                context_score = 1.0
            else:
                context_score = bigram_probs.get(
                    str(prev_label), {}
                ).get(str(c), 1e-6)
            scores.append((c, p * context_score))

        scores.sort(key=lambda x: x[1], reverse=True)
        best = scores[0][0]
        reranked.append({"true": entry["true"], "pred": best,
                         "group_id": group, "ann_idx": entry["ann_idx"]})
        prev_label = best

    return reranked