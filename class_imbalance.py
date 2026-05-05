"""
Question: how does Strategy B accuracy compare to the trivial
majority-class baseline as workload imbalance varies?

We sweep:
  - balanced (uniform)
  - zipf alpha=0.5 (mild skew)
  - zipf alpha=1.0 (strong skew)
  - single-topic with dominant fractions {30%, 50%, 70%, 90%}

For each, we report Strategy B accuracy AND the majority-class
baseline (= the largest class fraction). Lift = acc / baseline.
"""
import sys
sys.path.insert(0, "slip")

import numpy as np
from _common import (
    DATASETS, load_dataset, topk_ids_batch,
    subsample_balanced, subsample_zipf, subsample_single_topic,
    sample_anchors, save_result
)
from attack import build_shadow_graph, strategy_b

K = 100
M = 1000
N_ANCHORS = 5
N_SEEDS = 5

WORKLOADS = [
    ("balanced",      lambda q, l, M, s: subsample_balanced(q, l, M, seed=s)),
    ("zipf_0.5",      lambda q, l, M, s: subsample_zipf(q, l, M, alpha=0.5, seed=s)),
    ("zipf_1.0",      lambda q, l, M, s: subsample_zipf(q, l, M, alpha=1.0, seed=s)),
    ("dominant_0.30", lambda q, l, M, s: subsample_single_topic(q, l, M, dominant_frac=0.30, seed=s)),
    ("dominant_0.50", lambda q, l, M, s: subsample_single_topic(q, l, M, dominant_frac=0.50, seed=s)),
    ("dominant_0.70", lambda q, l, M, s: subsample_single_topic(q, l, M, dominant_frac=0.70, seed=s)),
    ("dominant_0.90", lambda q, l, M, s: subsample_single_topic(q, l, M, dominant_frac=0.90, seed=s)),
]


def majority_baseline(labels):
    """The largest class fraction = trivial majority-vote baseline."""
    if len(labels) == 0:
        return float("nan")
    counts = np.bincount(labels[labels >= 0])
    return float(counts.max() / len(labels))


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        per_dataset = {"dataset": spec["name"], "C": spec["C"], "k": K, "M": M,
                       "anchors_per_class": N_ANCHORS, "by_workload": {}}

        for wl_name, wl_fn in WORKLOADS:
            accs = []
            baselines = []
            for seed in range(N_SEEDS):
                q, q_lbl = wl_fn(q_full, q_lbl_full, M, seed)
                topk = topk_ids_batch(q, db, K)
                W = build_shadow_graph(topk)
                anchors = sample_anchors(q_lbl, N_ANCHORS, seed=seed)
                pred = strategy_b(W, anchors, n_classes=spec["C"])
                anchor_mask = np.zeros(len(q_lbl), dtype=bool)
                anchor_mask[list(anchors.keys())] = True
                non_anchor = ~anchor_mask
                if non_anchor.sum() > 0:
                    acc = float((pred[non_anchor] == q_lbl[non_anchor]).mean())
                    # baseline on non-anchor queries (same denominator)
                    base = majority_baseline(q_lbl[non_anchor])
                else:
                    acc = float("nan")
                    base = float("nan")
                accs.append(acc)
                baselines.append(base)

            mean_acc = float(np.mean(accs))
            mean_base = float(np.mean(baselines))
            lift = mean_acc / mean_base if mean_base > 0 else float("nan")

            per_dataset["by_workload"][wl_name] = {
                "accuracy": {
                    "mean": mean_acc,
                    "std": float(np.std(accs)),
                    "all": accs,
                },
                "majority_baseline": {
                    "mean": mean_base,
                    "std": float(np.std(baselines)),
                    "all": baselines,
                },
                "lift": lift,
            }
            print(f"  {wl_name:<15}: acc={mean_acc:.3f}  baseline={mean_base:.3f}  lift={lift:.2f}x")

        results.append(per_dataset)

    save_result("e5_class_imbalance", results)


if __name__ == "__main__":
    main()