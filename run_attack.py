"""
Run the SLIP attack on all 4 datasets and produce core Section VI numbers.

"headline" run:
  - For each dataset, compute top-k once.
  - Run Strategy A (uniform prior + Zipf-fit prior) on a Zipf-resampled query set.
  - Run Strategy B with anchors_per_class in {1, 2, 5, 10, 20}.
"""

import os
import json
import numpy as np

import sys
sys.path.insert(0, "slip")

from attack import (
    build_shadow_graph,
    spectral_cluster,
    estimate_n_clusters,
    strategy_a,
    strategy_b,
    cluster_purity,
    label_accuracy,
)

BASE = "slip"
EMB_DIR = f"{BASE}/embeddings"
LBL_DIR = f"{BASE}/labels"
RES_DIR = f"{BASE}/results"

K_DEFAULT = 100
N_SEEDS = 5

DATASETS = [
    {"name": "AG News",          "key": "agnews",   "M": 1000},
    {"name": "Yahoo Answers",    "key": "yahoo",    "M": 1000},
    {"name": "MedMCQA",          "key": "medmcqa",  "M": 1000},
    {"name": "CIFAR-100 (CLIP)", "key": "cifar100", "M": 2500},  # need more for B(20) at C=100
]


def topk_ids_batch(queries, db, k, batch_size=256):
    M = queries.shape[0]
    out = np.empty((M, k), dtype=np.int64)
    for i in range(0, M, batch_size):
        batch = queries[i : i + batch_size]
        sims = batch @ db.T
        out[i : i + batch_size] = np.argpartition(-sims, k, axis=1)[:, :k]
        for j, idxs in enumerate(out[i : i + batch_size]):
            row_sims = sims[j, idxs]
            sort_order = np.argsort(-row_sims)
            out[i + j] = idxs[sort_order]
    return out


def subsample_balanced(q, q_lbl, n_total, seed=42):
    """Subsample queries with approximately balanced classes."""
    rng = np.random.default_rng(seed)
    classes = np.unique(q_lbl[q_lbl >= 0])
    per_class = n_total // len(classes)
    indices = []
    for c in classes:
        idxs_c = np.where(q_lbl == c)[0]
        chosen = rng.choice(idxs_c, size=min(per_class, len(idxs_c)), replace=False)
        indices.extend(chosen)
    indices = np.array(indices)
    return q[indices], q_lbl[indices]


def subsample_zipf(q, q_lbl, n_total, alpha=1.0, seed=42):
    """Subsample queries with Zipf class distribution: pi_c proportional to 1/c^alpha."""
    rng = np.random.default_rng(seed)
    classes = sorted(np.unique(q_lbl[q_lbl >= 0]))
    C = len(classes)
    weights = np.array([1.0 / (c + 1) ** alpha for c in range(C)])
    weights = weights / weights.sum()
    counts = (weights * n_total).astype(int)
    counts = np.maximum(counts, 5)  # at least 5 per class
    indices = []
    rng.shuffle(classes)  # randomize class -> rank assignment
    for c, n_c in zip(classes, counts):
        idxs_c = np.where(q_lbl == c)[0]
        chosen = rng.choice(idxs_c, size=min(n_c, len(idxs_c)),
                            replace=len(idxs_c) < n_c)
        indices.extend(chosen)
    indices = np.array(indices)
    return q[indices], q_lbl[indices]


def run_one_dataset(spec, seed=42):
    print(f"\n{'='*60}")
    print(f"Dataset: {spec['name']}")
    print(f"{'='*60}")

    db = np.load(f"{EMB_DIR}/{spec['key']}_db.npy")
    q = np.load(f"{EMB_DIR}/{spec['key']}_queries.npy")
    q_lbl = np.load(f"{LBL_DIR}/{spec['key']}_query_labels.npy")
    print(f"DB={db.shape}, Q={q.shape}, classes={len(np.unique(q_lbl[q_lbl>=0]))}")

    C = len(np.unique(q_lbl[q_lbl >= 0]))
    M = spec["M"]
    out = {"dataset": spec["name"], "C": int(C), "k": K_DEFAULT, "M": M}

    # ---- Balanced workload ----
    print(f"\n[Balanced workload]")
    q_b, q_b_lbl = subsample_balanced(q, q_lbl, M, seed=seed)
    print(f"  Subsampled to {len(q_b)} queries (balanced)")

    print(f"  Computing top-{K_DEFAULT}...")
    topk_b = topk_ids_batch(q_b, db, K_DEFAULT)

    print(f"  Building shadow graph...")
    W_b = build_shadow_graph(topk_b, similarity="jaccard")

    cluster_labels_b = spectral_cluster(W_b, n_clusters=C, seed=seed)
    purity_b = cluster_purity(cluster_labels_b, q_b_lbl)
    print(f"  Cluster purity: {purity_b:.3f}")
    out["balanced_purity"] = float(purity_b)

    # Strategy A on balanced - uniform prior (expected: chance-level)
    accs_a_uniform = []
    for s in range(N_SEEDS):
        q_bs, q_bs_lbl = subsample_balanced(q, q_lbl, M, seed=s)
        topk_bs = topk_ids_batch(q_bs, db, K_DEFAULT)
        W_bs = build_shadow_graph(topk_bs, similarity="jaccard")
        cl = spectral_cluster(W_bs, n_clusters=C, seed=s)
        pred, _ = strategy_a(cl, np.ones(C) / C, seed=s)
        accs_a_uniform.append(label_accuracy(pred, q_bs_lbl))
    # for s in range(N_SEEDS):
    #     pred, _ = strategy_a(cluster_labels_b, np.ones(C) / C, seed=s)
    #     accs_a_uniform.append(label_accuracy(pred, q_b_lbl))
    # out["balanced_strategyA_uniform"] = {
    #     "mean": float(np.mean(accs_a_uniform)),
    #     "std": float(np.std(accs_a_uniform)),
    #     "all": [float(a) for a in accs_a_uniform],
    # }
    print(f"  Strategy A (uniform prior, balanced): "
          f"{np.mean(accs_a_uniform):.3f} ± {np.std(accs_a_uniform):.3f}")

    # Strategy B - varying anchor count
    out["balanced_strategyB"] = {}
    for n_anchors in [1, 2, 5, 10, 20]:
        accs = []
        for s in range(N_SEEDS):
            rng = np.random.default_rng(s)
            anchors = {}
            for c in np.unique(q_b_lbl):
                if c < 0:
                    continue
                idxs_c = np.where(q_b_lbl == c)[0]
                chosen = rng.choice(idxs_c,
                                    size=min(n_anchors, len(idxs_c)),
                                    replace=False)
                for idx in chosen:
                    anchors[int(idx)] = int(c)
            pred = strategy_b(W_b, anchors, n_classes=C)
            # Score only non-anchor queries
            anchor_mask = np.zeros(len(q_b_lbl), dtype=bool)
            anchor_mask[list(anchors.keys())] = True
            non_anchor = ~anchor_mask
            if non_anchor.sum() > 0:
                accs.append(float((pred[non_anchor] == q_b_lbl[non_anchor]).mean()))
            else:
                accs.append(float("nan"))
        out["balanced_strategyB"][n_anchors] = {
            "mean": float(np.mean(accs)),
            "std": float(np.std(accs)),
        }
        print(f"  Strategy B ({n_anchors:>2} anchors/class): "
              f"{np.mean(accs):.3f} ± {np.std(accs):.3f}")

    # ---- Zipf workload ----
    print(f"\n[Zipf workload (alpha=1.0)]")
    q_z, q_z_lbl = subsample_zipf(q, q_lbl, M,
                                   alpha=1.0, seed=seed)
    print(f"  Subsampled to {len(q_z)} queries (Zipf)")
    print(f"  Class distribution: {np.bincount(q_z_lbl).tolist()}")

    topk_z = topk_ids_batch(q_z, db, K_DEFAULT)
    W_z = build_shadow_graph(topk_z, similarity="jaccard")
    cluster_labels_z = spectral_cluster(W_z, n_clusters=C, seed=seed)
    purity_z = cluster_purity(cluster_labels_z, q_z_lbl)
    print(f"  Cluster purity: {purity_z:.3f}")
    out["zipf_purity"] = float(purity_z)

    # Strategy A on Zipf - true prior (the meaningful case for Strategy A)
    true_prior_z = np.bincount(q_z_lbl, minlength=C).astype(float)
    true_prior_z /= true_prior_z.sum()
    accs_a_zipf = []
    for s in range(N_SEEDS):
        q_zs, q_zs_lbl = subsample_zipf(q, q_lbl, M, alpha=1.0, seed=s)
        topk_zs = topk_ids_batch(q_zs, db, K_DEFAULT)
        W_zs = build_shadow_graph(topk_zs, similarity="jaccard")
        cl_z = spectral_cluster(W_zs, n_clusters=C, seed=s)
        prior_z = np.bincount(q_zs_lbl, minlength=C).astype(float)
        prior_z /= prior_z.sum()
        pred, _ = strategy_a(cl_z, prior_z, seed=s)
        accs_a_zipf.append(label_accuracy(pred, q_zs_lbl))
    print(f"  Strategy A (true prior, Zipf): "
          f"{np.mean(accs_a_zipf):.3f} ± {np.std(accs_a_zipf):.3f}")

    return out


def main():
    os.makedirs(RES_DIR, exist_ok=True)

    all_results = []
    for spec in DATASETS:
        try:
            r = run_one_dataset(spec)
            all_results.append(r)
        except Exception as e:
            print(f"[ERROR] {spec['name']}: {e}")
            import traceback
            traceback.print_exc()

    with open(f"{RES_DIR}/headline.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\nSaved to results/headline.json")


if __name__ == "__main__":
    main()