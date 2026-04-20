def rerank_with_context(topk_results, bigram_probs):
    reranked = []

    for i in range(len(topk_results)):
        entry = topk_results[i]

        prev_label = None
        if i > 0:
            prev_label = topk_results[i - 1]["topk_indices"][0]

        candidates = entry["topk_indices"]
        probs = entry["topk_probs"]

        scores = []

        for c, p in zip(candidates, probs):
            context_score = 1.0

            if prev_label is not None:
                context_score = bigram_probs.get(prev_label, {}).get(c, 1e-6)

            final_score = p * context_score
            scores.append((c, final_score))

        scores.sort(key=lambda x: x[1], reverse=True)

        reranked.append(scores[0][0])

    return reranked