"""
Question: how does Strategy B accuracy scale with anchors/class?
Already have {1, 2, 5, 10, 20} from headline. Add {50, 100} to see saturation.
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
M = 1000
N_SEEDS = 3   # fewer seeds since we already have N_SEEDS=5 for low values
ANCHOR_BUDGETS = [1, 2, 5, 10, 20, 50, 100]


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        per_dataset = {"dataset": spec["name"], "C": spec["C"], "k": K, "M": M,
                       "anchor_budgets": ANCHOR_BUDGETS, "by_anchors": {}}

        for n_anch in ANCHOR_BUDGETS:
            # Skip if n_anch * C > M (would need more anchors than queries)
            if n_anch * spec["C"] > M * 0.9:
                print(f"  skipping {n_anch} anchors/class (too many for M={M})")
                continue

            accs = []
            for seed in range(N_SEEDS):
                q, q_lbl = subsample_balanced(q_full, q_lbl_full, M, seed=seed)
                topk = topk_ids_batch(q, db, K)
                W = build_shadow_graph(topk)
                anchors = sample_anchors(q_lbl, n_anch, seed=seed)
                pred = strategy_b(W, anchors, n_classes=spec["C"])
                acc = eval_accuracy(pred, q_lbl, anchors)
                accs.append(acc)
            per_dataset["by_anchors"][n_anch] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "all": accs,
            }
            print(f"  B({n_anch:>3}): {np.mean(accs):.3f} ± {np.std(accs):.3f}")

        results.append(per_dataset)

    save_result("anchor_extended", results)


if __name__ == "__main__":
    main()
