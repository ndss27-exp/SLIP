"""
Question: how does attack degrade when the observed query stream is
polluted with queries from other tenants/topics?

We simulate this by injecting a fraction eta of queries from
"out-of-distribution" classes into the observed set. The attack runs
on the polluted set; we report accuracy on the GENUINE subset.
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
M_TARGET = 1000
N_ANCHORS = 5
N_SEEDS = 5
NOISE_RATES = [0.0, 0.10, 0.20, 0.30, 0.50]

def get_ood_noise_pool(target_db, dataset_key):
    M_noise = 20000  # large pool of noise queries to sample from
    feat_dim = target_db.shape[1]
    rng = np.random.default_rng(seed=42)

    noise_queries = rng.normal(0, 1, (M_noise, feat_dim)).astype(np.float32)
    return noise_queries

def inject_noise(q_target, lbl_target, q_noise_pool,
                 noise_rate, seed=42):
    """
    Inject noise queries into target query set.
    Noise queries have labels = -1 (sentinel). The attack runs on all
    queries; accuracy is computed only on the original target set.
    """
    rng = np.random.default_rng(seed)
    M_target = len(q_target)
    n_noise = int(M_target * noise_rate / max(1 - noise_rate, 0.01))
    if n_noise == 0:
        return q_target.copy(), lbl_target.copy(), np.arange(M_target)

    noise_idx = rng.choice(len(q_noise_pool), size=min(n_noise, len(q_noise_pool)),
                           replace=False)
    q_noise = q_noise_pool[noise_idx]

    q_combined = np.vstack([q_target, q_noise])
    # We "know" target labels are real, but we DON'T have ground truth for
    # noise queries from the attacker's perspective; they're just polluted
    # observations.
    lbl_combined = np.concatenate([lbl_target, np.full(len(q_noise), -1)])
    target_indices = np.arange(M_target)
    return q_combined, lbl_combined, target_indices


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        all_classes = sorted(np.unique(q_lbl_full[q_lbl_full >= 0]).tolist())
        target_classes = set(all_classes)
        target_C = len(target_classes)

        target_mask = np.isin(q_lbl_full, list(target_classes))
        q_target_pool = q_full[target_mask]
        lbl_target_pool = q_lbl_full[target_mask]

        q_noise_pool = get_ood_noise_pool(db, spec["key"])
        print(f"  OOD noise: Gaussian (same dim as target, uncorrelated)")

        # if spec["C"] >= 4:
        #     n_target_classes = spec["C"] // 2
        #     target_classes = set(all_classes[:n_target_classes])
        #     noise_classes = set(all_classes[n_target_classes:])
        # else:
        #     # Too few classes — use all as target, noise from random shuffle
        #     target_classes = set(all_classes)
        #     noise_classes = set()  # no noise possible

        # Restrict q_full / q_lbl_full to target / noise classes
        # target_mask = np.isin(q_lbl_full, list(target_classes))
        # q_target_pool = q_full[target_mask]
        # lbl_target_pool = q_lbl_full[target_mask]

        # if len(noise_classes) > 0:
        #     noise_mask = np.isin(q_lbl_full, list(noise_classes))
        #     q_noise_pool = q_full[noise_mask]
        #     lbl_noise_pool = q_lbl_full[noise_mask]
        # else:
        #     q_noise_pool = np.zeros((0, q_full.shape[1]), dtype=q_full.dtype)
        #     lbl_noise_pool = np.zeros(0, dtype=q_lbl_full.dtype)

        # # The "target C" for the attack is len(target_classes)
        # target_C = len(target_classes)

        per_dataset = {
            "dataset": spec["name"],
            "C": target_C,
            "k": K, "M": M_TARGET,
            "anchors_per_class": N_ANCHORS,
            "noise_rates": NOISE_RATES,
            "by_noise_rate": {}
        }

        for eta in NOISE_RATES:
            if eta > 0 and len(q_noise_pool) == 0:
                continue
            accs = []
            for seed in range(N_SEEDS):
                # Sample target queries
                q_t, lbl_t = subsample_balanced(q_target_pool, lbl_target_pool,
                                                  M_TARGET, seed=seed)
                # Inject noise
                q_all, lbl_all, target_idx = inject_noise(
                    q_t, lbl_t, q_noise_pool, eta, seed=seed)

                topk = topk_ids_batch(q_all, db, K)
                W = build_shadow_graph(topk)
                # Anchors only from target queries (real labels)
                anchors_t = sample_anchors(lbl_t, N_ANCHORS, seed=seed)
                # Adjust indices: anchors are at original target idx
                anchors_combined = {int(target_idx[idx]): lbl
                                     for idx, lbl in anchors_t.items()
                                     if idx < len(target_idx)}
                # Run attack — propagate within target's class space
                # Note: anchor labels are in [0, max(target_classes)], not contiguous,
                # so we pass max+1 as n_classes to size the propagation matrix.
                n_classes_for_prop = max(target_classes) + 1
                pred = strategy_b(W, anchors_combined, n_classes=n_classes_for_prop)
                # Accuracy on non-anchor target queries only
                pred_target = pred[target_idx]
                # mask out anchors (which have idx in anchors_combined)
                anchor_target_idx = set(idx for idx in anchors_combined.keys()
                                          if idx in set(target_idx.tolist()))
                non_anchor_mask = np.array([
                    int(target_idx[i]) not in anchor_target_idx
                    for i in range(len(target_idx))
                ])
                if non_anchor_mask.sum() > 0:
                    acc = float((pred_target[non_anchor_mask] == lbl_t[non_anchor_mask]).mean())
                else:
                    acc = float("nan")
                accs.append(acc)
            per_dataset["by_noise_rate"][f"{eta:.2f}"] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "all": accs,
            }
            print(f"  noise={eta*100:>4.0f}%: {np.mean(accs):.3f} ± {np.std(accs):.3f}")

        results.append(per_dataset)

    save_result("tenant_noise", results)


if __name__ == "__main__":
    main()
