"""
Question: if the server returns fewer IDs (k=5 vs k=100), how much
does attack accuracy drop?
"""
import sys
sys.path.insert(0, "slip")

import numpy as np
from _common import (
    DATASETS, load_dataset, topk_ids_batch, subsample_balanced,
    sample_anchors, save_result
)
from attack import build_shadow_graph, strategy_b

M = 1000
N_ANCHORS = 5
N_SEEDS = 5
K_VALUES = [5, 10, 20, 50, 100]   # 100 is "no defense" baseline


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        per_dataset = {"dataset": spec["name"], "C": spec["C"], "M": M,
                       "anchors_per_class": N_ANCHORS, "k_values": K_VALUES,
                       "by_k": {}}

        for k in K_VALUES:
            accs = []
            for seed in range(N_SEEDS):
                q, q_lbl = subsample_balanced(q_full, q_lbl_full, M, seed=seed)
                topk = topk_ids_batch(q, db, k)
                W = build_shadow_graph(topk)
                anchors = sample_anchors(q_lbl, N_ANCHORS, seed=seed)
                pred = strategy_b(W, anchors, n_classes=spec["C"])
                anchor_mask = np.zeros(len(q_lbl), dtype=bool)
                anchor_mask[list(anchors.keys())] = True
                non_anchor = ~anchor_mask
                acc = float((pred[non_anchor] == q_lbl[non_anchor]).mean()) if non_anchor.sum() > 0 else float("nan")
                accs.append(acc)
            per_dataset["by_k"][k] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "all": accs,
            }
            print(f"  k={k:>3}: {np.mean(accs):.3f} ± {np.std(accs):.3f}")

        results.append(per_dataset)

    save_result("defense_smaller_k", results)


if __name__ == "__main__":
    main()
