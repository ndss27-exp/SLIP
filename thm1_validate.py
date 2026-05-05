"""
Validate Theorem 1 on the four datasets and generate Section IV.E table.
"""

import os
import json
import numpy as np
from tqdm import tqdm

BASE = "slip"
EMB_DIR = f"{BASE}/embeddings"
LBL_DIR = f"{BASE}/labels"
RES_DIR = f"{BASE}/results"

DATASETS = [
    {
        "name": "AG News",
        "db": f"{EMB_DIR}/agnews_db.npy",
        "q": f"{EMB_DIR}/agnews_queries.npy",
        "q_lbl": f"{LBL_DIR}/agnews_query_labels.npy",
    },
    {
        "name": "Yahoo Answers",
        "db": f"{EMB_DIR}/yahoo_db.npy",
        "q": f"{EMB_DIR}/yahoo_queries.npy",
        "q_lbl": f"{LBL_DIR}/yahoo_query_labels.npy",
    },
    {
        "name": "MedMCQA",
        "db": f"{EMB_DIR}/medmcqa_db.npy",
        "q": f"{EMB_DIR}/medmcqa_queries.npy",
        "q_lbl": f"{LBL_DIR}/medmcqa_query_labels.npy",
    },
    {
        "name": "CIFAR-100 (CLIP)",
        "db": f"{EMB_DIR}/cifar100_db.npy",
        "q": f"{EMB_DIR}/cifar100_queries.npy",
        "q_lbl": f"{LBL_DIR}/cifar100_query_labels.npy",
    },
]


def jaccard(s1, s2):
    s1, s2 = set(s1), set(s2)
    return len(s1 & s2) / len(s1 | s2) if s1 | s2 else 0.0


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


def observed_overlap(topk_lists, labels, n_pairs=10000, seed=42):
    rng = np.random.default_rng(seed)
    valid = np.where(labels >= 0)[0]
    if len(valid) < 100:
        raise ValueError("Too few labeled queries")

    intras, inters = [], []
    n_attempts = 0
    while len(intras) + len(inters) < n_pairs and n_attempts < n_pairs * 5:
        i, j = rng.choice(valid, size=2, replace=False)
        w = jaccard(topk_lists[i], topk_lists[j])
        if labels[i] == labels[j]:
            intras.append(w)
        else:
            inters.append(w)
        n_attempts += 1

    return {
        "intra_mean": float(np.mean(intras)),
        "inter_mean": float(np.mean(inters)),
        "intra_std": float(np.std(intras)),
        "inter_std": float(np.std(inters)),
        "n_intra": len(intras),
        "n_inter": len(inters),
        "ratio": float(np.mean(intras) / np.mean(inters)) if np.mean(inters) > 1e-9 else float("inf"),
    }


def predicted_overlap_mc(queries, labels, db, k, n_samples=2000, seed=42):
    """Monte-Carlo prediction under fitted class-conditional Gaussian model."""
    rng = np.random.default_rng(seed)
    valid = labels >= 0
    queries_v = queries[valid]
    labels_v = labels[valid]
    classes = np.unique(labels_v)

    means, stds = {}, {}
    for c in classes:
        pts = queries_v[labels_v == c]
        if len(pts) < 2:
            continue
        means[c] = pts.mean(axis=0)
        stds[c] = pts.std(axis=0) + 1e-6

    valid_classes = list(means.keys())
    samples_per_class = max(1, n_samples // len(valid_classes))
    synth_queries, synth_labels = [], []
    for c in valid_classes:
        s = rng.normal(loc=means[c], scale=stds[c],
                       size=(samples_per_class, queries.shape[1]))
        s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-9
        synth_queries.append(s.astype(np.float32))
        synth_labels.extend([c] * samples_per_class)
    synth_queries = np.vstack(synth_queries)
    synth_labels = np.array(synth_labels)

    topk_synth = topk_ids_batch(synth_queries, db, k)
    obs = observed_overlap(topk_synth, synth_labels, n_pairs=5000, seed=seed)
    return obs["ratio"]


def run_dataset(spec, k=20):
    print(f"\n=== {spec['name']} ===")
    db = np.load(spec["db"])
    q = np.load(spec["q"])
    q_lbl = np.load(spec["q_lbl"])
    valid = q_lbl >= 0
    print(f"  DB: {db.shape}, Queries: {q.shape}, "
          f"#valid={valid.sum()}, #classes={len(np.unique(q_lbl[valid]))}")

    print(f"  Computing top-{k} for all queries...")
    topk = topk_ids_batch(q, db, k)

    print(f"  Computing observed overlap (10K pairs)...")
    obs = observed_overlap(topk, q_lbl)

    print(f"  Computing MC-predicted overlap...")
    pred = predicted_overlap_mc(q, q_lbl, db, k)

    result = {
        "dataset": spec["name"],
        "k": k,
        "n_db": int(db.shape[0]),
        "n_queries": int(q.shape[0]),
        "n_classes": int(len(np.unique(q_lbl[valid]))),
        **obs,
        "predicted_ratio": pred,
    }
    print(
        f"  intra={obs['intra_mean']:.4f}  inter={obs['inter_mean']:.4f}  "
        f"observed={obs['ratio']:.2f}x  predicted={pred:.2f}x"
    )
    return result


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    results = []
    for spec in DATASETS:
        if not all(os.path.exists(spec[k]) for k in ["db", "q", "q_lbl"]):
            print(f"[SKIP] {spec['name']}: embeddings not found")
            continue
        try:
            results.append(run_dataset(spec))
        except Exception as e:
            print(f"[ERROR] {spec['name']}: {e}")
            import traceback
            traceback.print_exc()

    with open(f"{RES_DIR}/thm1_validation.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("LaTeX-ready table for Section IV.E:")
    print("=" * 60)
    for r in results:
        print(
            f"{r['dataset']:<20} & {r['predicted_ratio']:.1f}$\\times$ & "
            f"{r['ratio']:.1f}$\\times$ \\\\"
        )

    print("\nFull JSON saved to thm1_validation.json")


if __name__ == "__main__":
    main()
