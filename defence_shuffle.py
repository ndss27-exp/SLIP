"""
Question: does shuffling the rank order of returned IDs reduce attack accuracy?
"""
import sys
sys.path.insert(0, "slip")

import numpy as np
from _common import (
    DATASETS, load_dataset, topk_ids_batch, subsample_balanced,
    sample_anchors, save_result
)
from attack import build_shadow_graph, strategy_b

K = 100
M = 1000
N_ANCHORS = 5
N_SEEDS = 5


def shuffle_rank(topk, seed=42):
    rng = np.random.default_rng(seed)
    out = topk.copy()
    for i in range(out.shape[0]):
        rng.shuffle(out[i])
    return out


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        per_dataset = {"dataset": spec["name"], "C": spec["C"], "k": K, "M": M,
                       "anchors_per_class": N_ANCHORS,
                       "no_shuffle": {"all": []}, "shuffled": {"all": []}}

        for seed in range(N_SEEDS):
            q, q_lbl = subsample_balanced(q_full, q_lbl_full, M, seed=seed)
            topk = topk_ids_batch(q, db, K)
            topk_shuf = shuffle_rank(topk, seed=seed)
            anchors = sample_anchors(q_lbl, N_ANCHORS, seed=seed)
            anchor_mask = np.zeros(len(q_lbl), dtype=bool)
            anchor_mask[list(anchors.keys())] = True
            non_anchor = ~anchor_mask

            # No shuffle
            W = build_shadow_graph(topk)
            pred = strategy_b(W, anchors, n_classes=spec["C"])
            acc = float((pred[non_anchor] == q_lbl[non_anchor]).mean()) if non_anchor.sum() > 0 else float("nan")
            per_dataset["no_shuffle"]["all"].append(acc)

            # Shuffled
            W_shuf = build_shadow_graph(topk_shuf)
            pred_shuf = strategy_b(W_shuf, anchors, n_classes=spec["C"])
            acc_shuf = float((pred_shuf[non_anchor] == q_lbl[non_anchor]).mean()) if non_anchor.sum() > 0 else float("nan")
            per_dataset["shuffled"]["all"].append(acc_shuf)

        per_dataset["no_shuffle"]["mean"] = float(np.mean(per_dataset["no_shuffle"]["all"]))
        per_dataset["no_shuffle"]["std"] = float(np.std(per_dataset["no_shuffle"]["all"]))
        per_dataset["shuffled"]["mean"] = float(np.mean(per_dataset["shuffled"]["all"]))
        per_dataset["shuffled"]["std"] = float(np.std(per_dataset["shuffled"]["all"]))

        print(f"  no shuffle: {per_dataset['no_shuffle']['mean']:.3f} ± {per_dataset['no_shuffle']['std']:.3f}")
        print(f"  shuffled:   {per_dataset['shuffled']['mean']:.3f} ± {per_dataset['shuffled']['std']:.3f}")

        results.append(per_dataset)

    save_result("defense_shuffle", results)


if __name__ == "__main__":
    main()
