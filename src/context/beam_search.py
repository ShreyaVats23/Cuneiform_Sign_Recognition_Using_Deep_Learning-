import math

def beam_search_sequence(results, bigram_probs, beam_width=3):
    results = sorted(results, key=lambda x: (x["group_id"], x["ann_idx"]))

    sequences = []
    current_group = None
    beams = []

    for r in results:
        group = r["group_id"]

        if group != current_group:
            if beams:
                best_seq = max(beams, key=lambda x: x["score"])
                sequences.extend(best_seq["sequence"])

            beams = [{"sequence": [], "score": 0.0}]
            current_group = group

        new_beams = []

        for beam in beams:
            prev = beam["sequence"][-1]["pred"] if beam["sequence"] else None

            for cand, prob in zip(r["topk_indices"], r["topk_probs"]):

                if prev is None:
                    context = 1.0
                else:
                    context = bigram_probs.get(str(prev), {}).get(str(cand), 1e-6)

                score = beam["score"] + math.log(prob + 1e-8) + math.log(context + 1e-8)

                new_seq = beam["sequence"] + [{
                    "true": r["true"],
                    "pred": cand
                }]

                new_beams.append({
                    "sequence": new_seq,
                    "score": score
                })

        beams = sorted(new_beams, key=lambda x: x["score"], reverse=True)[:beam_width]

    if beams:
        best_seq = max(beams, key=lambda x: x["score"])
        sequences.extend(best_seq["sequence"])

    return sequences