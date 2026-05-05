"""
Question: does using rank order (instead of unordered set) of returned
IDs improve attack accuracy?
"""
import sys
sys.path.insert(0, "/content")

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
RBO_P = 0.9   # standard RBO persistence parameter


def rbo(list_a, list_b, p=RBO_P):
    """
    Rank-Biased Overlap.
    list_a, list_b are ordered lists of IDs (rank 0 = best).
    """
    sa = set()
    sb = set()
    overlap = 0.0
    weight_sum = 0.0
    L = max(len(list_a), len(list_b))
    for d in range(L):
        if d < len(list_a):
            sa.add(int(list_a[d]))
        if d < len(list_b):
            sb.add(int(list_b[d]))
        agreement = len(sa & sb) / (d + 1)
        weight = (1 - p) * (p ** d)
        overlap += agreement * weight
        weight_sum += weight
    # Normalize so RBO ∈ [0, 1] for finite lists
    return overlap / max(weight_sum, 1e-9)


def build_rbo_graph(topk_lists, p=RBO_P):
    """Pairwise RBO matrix on ordered top-k lists."""
    M = topk_lists.shape[0]
    W = np.zeros((M, M), dtype=np.float32)
    for i in range(M):
        for j in range(i + 1, M):
            w = rbo(topk_lists[i], topk_lists[j], p=p)
            W[i, j] = W[j, i] = w
    return W


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        per_dataset = {"dataset": spec["name"], "C": spec["C"], "k": K, "M": M,
                       "anchors_per_class": N_ANCHORS,
                       "rbo_p": RBO_P,
                       "jaccard": {"all": []}, "rbo": {"all": []}}

        for seed in range(N_SEEDS):
            q, q_lbl = subsample_balanced(q_full, q_lbl_full, M, seed=seed)
            topk = topk_ids_batch(q, db, K)
            anchors = sample_anchors(q_lbl, N_ANCHORS, seed=seed)
            anchor_mask = np.zeros(len(q_lbl), dtype=bool)
            anchor_mask[list(anchors.keys())] = True
            non_anchor = ~anchor_mask

            # Jaccard variant
            W_jac = build_shadow_graph(topk)
            pred_jac = strategy_b(W_jac, anchors, n_classes=spec["C"])
            acc_jac = float((pred_jac[non_anchor] == q_lbl[non_anchor]).mean()) if non_anchor.sum() > 0 else float("nan")
            per_dataset["jaccard"]["all"].append(acc_jac)

            # RBO variant (rank-aware)
            W_rbo = build_rbo_graph(topk, p=RBO_P)
            pred_rbo = strategy_b(W_rbo, anchors, n_classes=spec["C"])
            acc_rbo = float((pred_rbo[non_anchor] == q_lbl[non_anchor]).mean()) if non_anchor.sum() > 0 else float("nan")
            per_dataset["rbo"]["all"].append(acc_rbo)

            print(f"  seed {seed}: Jaccard={acc_jac:.3f}, RBO={acc_rbo:.3f}")

        per_dataset["jaccard"]["mean"] = float(np.mean(per_dataset["jaccard"]["all"]))
        per_dataset["jaccard"]["std"] = float(np.std(per_dataset["jaccard"]["all"]))
        per_dataset["rbo"]["mean"] = float(np.mean(per_dataset["rbo"]["all"]))
        per_dataset["rbo"]["std"] = float(np.std(per_dataset["rbo"]["all"]))

        print(f"  Jaccard: {per_dataset['jaccard']['mean']:.3f} ± {per_dataset['jaccard']['std']:.3f}")
        print(f"  RBO:     {per_dataset['rbo']['mean']:.3f} ± {per_dataset['rbo']['std']:.3f}")

        results.append(per_dataset)

    save_result("e8_rank_ablation", results)


if __name__ == "__main__":
    main()
