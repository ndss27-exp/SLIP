"""
Question: if the server replaces a fraction rho of returned IDs with
random IDs, how much does attack accuracy degrade?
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
DECOY_RATES = [0.0, 0.10, 0.20, 0.40]


def inject_decoys(topk, db_size, decoy_rate, seed=42):
    """
    Replace decoy_rate fraction of each row's IDs with random IDs from [0, db_size).
    """
    rng = np.random.default_rng(seed)
    M, k = topk.shape
    n_replace = int(round(k * decoy_rate))
    if n_replace == 0:
        return topk.copy()
    out = topk.copy()
    for i in range(M):
        # Pick which positions to replace
        replace_pos = rng.choice(k, size=n_replace, replace=False)
        # Pick random IDs not already in this row's top-k
        existing = set(out[i].tolist())
        candidates = []
        while len(candidates) < n_replace:
            cand = int(rng.integers(0, db_size))
            if cand not in existing:
                candidates.append(cand)
                existing.add(cand)
        for pos, cand in zip(replace_pos, candidates):
            out[i, pos] = cand
    return out


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        per_dataset = {"dataset": spec["name"], "C": spec["C"], "k": K, "M": M,
                       "anchors_per_class": N_ANCHORS,
                       "decoy_rates": DECOY_RATES,
                       "by_decoy_rate": {}}

        for rho in DECOY_RATES:
            accs = []
            for seed in range(N_SEEDS):
                q, q_lbl = subsample_balanced(q_full, q_lbl_full, M, seed=seed)
                topk_clean = topk_ids_batch(q, db, K)
                topk_polluted = inject_decoys(topk_clean, db.shape[0], rho, seed=seed)
                W = build_shadow_graph(topk_polluted)
                anchors = sample_anchors(q_lbl, N_ANCHORS, seed=seed)
                pred = strategy_b(W, anchors, n_classes=spec["C"])
                anchor_mask = np.zeros(len(q_lbl), dtype=bool)
                anchor_mask[list(anchors.keys())] = True
                non_anchor = ~anchor_mask
                acc = float((pred[non_anchor] == q_lbl[non_anchor]).mean()) if non_anchor.sum() > 0 else float("nan")
                accs.append(acc)
            per_dataset["by_decoy_rate"][f"{rho:.2f}"] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "all": accs,
            }
            print(f"  rho={rho*100:>4.0f}%: {np.mean(accs):.3f} ± {np.std(accs):.3f}")

        results.append(per_dataset)

    save_result("defense_decoy", results)


if __name__ == "__main__":
    main()
