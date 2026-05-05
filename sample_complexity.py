"""
Question: how does attack accuracy scale with M?
"""
import sys
sys.path.insert(0, "slip")

import numpy as np
from _common import (
    DATASETS, load_dataset, topk_ids_batch, subsample_balanced,
    sample_anchors, save_result, eval_accuracy
)
from attack import build_shadow_graph, strategy_b

K = 100
N_ANCHORS = 5  # 5 anchors per class fixed
N_SEEDS = 5
M_VALUES = [100, 200, 500, 1000, 2000, 5000]


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        per_dataset = {"dataset": spec["name"], "C": spec["C"], "k": K,
                       "anchors_per_class": N_ANCHORS, "M_values": M_VALUES,
                       "by_M": {}}

        for M in M_VALUES:
            # Skip if M is too small for required anchors
            if N_ANCHORS * spec["C"] > M * 0.9:  # need some non-anchor queries to evaluate accuracy
                print(f"  skipping M={M} (need {N_ANCHORS*spec['C']} anchors)")
                continue

            accs = []
            for seed in range(N_SEEDS):
                q, q_lbl = subsample_balanced(q_full, q_lbl_full, M, seed=seed)
                topk = topk_ids_batch(q, db, K)
                W = build_shadow_graph(topk)
                anchors = sample_anchors(q_lbl, N_ANCHORS, seed=seed)
                pred = strategy_b(W, anchors, n_classes=spec["C"])
                acc = eval_accuracy(pred, q_lbl, anchors)
                accs.append(acc)
            per_dataset["by_M"][M] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "all": accs,
            }
            print(f"  M={M:>5}: {np.mean(accs):.3f} ± {np.std(accs):.3f}")

        results.append(per_dataset)

    save_result("sample_complexity", results)


if __name__ == "__main__":
    main()
