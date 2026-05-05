"""
Question: how does attack scale with k?
"""
import sys
sys.path.insert(0, "slip")

import numpy as np
from _common import (
    DATASETS, load_dataset, topk_ids_batch, subsample_balanced,
    sample_anchors, save_result, eval_accuracy
)
from attack import build_shadow_graph, strategy_b

M = 1000
N_ANCHORS = 5
N_SEEDS = 5
K_VALUES = [20, 50, 100, 200, 500]


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        # Cap k at db size
        k_values = [k for k in K_VALUES if k <= db.shape[0] // 10]

        per_dataset = {"dataset": spec["name"], "C": spec["C"], "M": M,
                       "anchors_per_class": N_ANCHORS, "k_values": k_values,
                       "by_k": {}}

        # Subsample queries once per seed (independent of k)
        for k in k_values:
            accs = []
            for seed in range(N_SEEDS):
                q, q_lbl = subsample_balanced(q_full, q_lbl_full, M, seed=seed)
                topk = topk_ids_batch(q, db, k)
                W = build_shadow_graph(topk)
                anchors = sample_anchors(q_lbl, N_ANCHORS, seed=seed)
                pred = strategy_b(W, anchors, n_classes=spec["C"])
                acc = eval_accuracy(pred, q_lbl, anchors)
                accs.append(acc)
            per_dataset["by_k"][k] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "all": accs,
            }
            print(f"  k={k:>4}: {np.mean(accs):.3f} ± {np.std(accs):.3f}")

        results.append(per_dataset)

    save_result("k_variation", results)


if __name__ == "__main__":
    main()
