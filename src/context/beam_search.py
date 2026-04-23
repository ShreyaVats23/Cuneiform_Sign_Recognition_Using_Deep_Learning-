import math

def beam_search_sequence(results, bigram_probs, trigram_probs=None, beam_width=3, context_weight=0.1):
    """
    Beam search over a sequence of sign predictions.

    For each position, scores each candidate using:
      1. Trigram context  P(curr | prev2, prev1)  — if available
      2. Bigram fallback  P(curr | prev1)          — if trigram not seen
      3. Uniform fallback 1e-6                     — if neither seen

    Final score = log(visual_prob) * 3 + log(language_prob) * context_weight

    Args:
        results:         list of top-k prediction dicts from get_topk_predictions()
        bigram_probs:    dict of bigram language model probabilities
        trigram_probs:   dict of trigram language model probabilities (optional)
        beam_width:      number of beams to maintain at each step
        context_weight:  weight applied to log(language_prob).
                         0.1 = weak context influence (default, safe)
                         0.3 = moderate context influence
                         0.5 = strong context influence
    """
    results = sorted(results, key=lambda x: (x["group_id"], x["ann_idx"]))

    sequences = []
    current_group = None
    beams = []

    for r in results:
        group = r["group_id"]

        # New tablet/segment — flush best beam from previous group
        if group != current_group:
            if beams:
                best_seq = max(beams, key=lambda x: x["score"])
                sequences.extend(best_seq["sequence"])
            beams = [{"sequence": [], "score": 0.0}]
            current_group = group

        new_beams = []

        for beam in beams:
            seq = beam["sequence"]
            prev1 = seq[-1]["pred"] if len(seq) >= 1 else None
            prev2 = seq[-2]["pred"] if len(seq) >= 2 else None

            for cand, prob in zip(r["topk_indices"], r["topk_probs"]):
                # --- language model score (trigram → bigram → uniform) ---
                context = None

                if trigram_probs is not None and prev2 is not None and prev1 is not None:
                    context = (
                        trigram_probs
                        .get(str(prev2), {})
                        .get(str(prev1), {})
                        .get(str(cand), None)
                    )

                if context is None and prev1 is not None:
                    context = (
                        bigram_probs
                        .get(str(prev1), {})
                        .get(str(cand), None)
                    )

                if context is None:
                    context = 1e-6

                score = (
                    beam["score"]
                    + math.log(prob + 1e-8) * 3
                    + math.log(context + 1e-8) * context_weight
                )

                new_seq = seq + [{
                    "true":     r["true"],
                    "pred":     cand,
                    "group_id": r["group_id"],
                    "ann_idx":  r["ann_idx"],
                }]

                new_beams.append({"sequence": new_seq, "score": score})

        # Keep only the top beam_width beams
        beams = sorted(new_beams, key=lambda x: x["score"], reverse=True)[:beam_width]

    # Flush the last group
    if beams:
        best_seq = max(beams, key=lambda x: x["score"])
        sequences.extend(best_seq["sequence"])

    return sequences