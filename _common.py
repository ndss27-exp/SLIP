import os
import numpy as np

BASE = "slip"
EMB_DIR = f"{BASE}/embeddings"
LBL_DIR = f"{BASE}/labels"
RES_DIR = f"{BASE}/results"
os.makedirs(RES_DIR, exist_ok=True)


DATASETS = [
    {"name": "AG News",          "key": "agnews",   "C": 4},
    {"name": "Yahoo Answers",    "key": "yahoo",    "C": 10},
    {"name": "MedMCQA",          "key": "medmcqa",  "C": 21},
    {"name": "CIFAR-100 (CLIP)", "key": "cifar100", "C": 100},
]


def load_dataset(key):
    """Load (db, queries, query_labels)."""
    db = np.load(f"{EMB_DIR}/{key}_db.npy")
    q = np.load(f"{EMB_DIR}/{key}_queries.npy")
    q_lbl = np.load(f"{LBL_DIR}/{key}_query_labels.npy")
    return db, q, q_lbl


def topk_ids_batch(queries, db, k, batch_size=256):
    """Top-k retrieval, sorted by similarity descending."""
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
    return q[indices], q_lbl[indices]


def subsample_zipf(q, q_lbl, n_total, alpha=1.0, seed=42):
    """Subsample with Zipf distribution: pi_c proportional to 1/c^alpha."""
    rng = np.random.default_rng(seed)
    classes = sorted(np.unique(q_lbl[q_lbl >= 0]).tolist())
    C = len(classes)
    weights = np.array([1.0 / (i + 1) ** alpha for i in range(C)])
    weights = weights / weights.sum()
    counts = (weights * n_total).astype(int)
    counts = np.maximum(counts, 5)
    rng.shuffle(classes)
    indices = []
    for c, n_c in zip(classes, counts):
        idxs_c = np.where(q_lbl == c)[0]
        chosen = rng.choice(idxs_c, size=min(n_c, len(idxs_c)),
                            replace=len(idxs_c) < n_c)
        indices.extend(chosen)
    return q[indices], q_lbl[indices]


def subsample_single_topic(q, q_lbl, n_total, dominant_frac=0.9, seed=42):
    """Single-topic skew: dominant_frac queries from one class, rest spread."""
    rng = np.random.default_rng(seed)
    classes = sorted(np.unique(q_lbl[q_lbl >= 0]).tolist())
    C = len(classes)
    dominant = rng.choice(classes)
    n_dominant = int(n_total * dominant_frac)
    n_other = n_total - n_dominant
    per_other = max(1, n_other // (C - 1))

    indices = []
    # Dominant class
    idxs_dom = np.where(q_lbl == dominant)[0]
    chosen = rng.choice(idxs_dom, size=min(n_dominant, len(idxs_dom)),
                        replace=len(idxs_dom) < n_dominant)
    indices.extend(chosen)
    # Other classes
    for c in classes:
        if c == dominant:
            continue
        idxs_c = np.where(q_lbl == c)[0]
        chosen = rng.choice(idxs_c, size=min(per_other, len(idxs_c)),
                            replace=False)
        indices.extend(chosen)

    return q[indices], q_lbl[indices]


def sample_anchors(q_lbl, n_per_class, seed=42):
    """Sample n_per_class anchors per class. Returns dict {idx: label}."""
    rng = np.random.default_rng(seed)
    anchors = {}
    for c in np.unique(q_lbl):
        if c < 0:
            continue
        idxs_c = np.where(q_lbl == c)[0]
        chosen = rng.choice(idxs_c,
                            size=min(n_per_class, len(idxs_c)),
                            replace=False)
        for idx in chosen:
            anchors[int(idx)] = int(c)
    return anchors

def eval_accuracy(pred, true_labels, anchors):
    """Accuracy on non-anchor queries only."""
    mask = np.ones(len(true_labels), dtype=bool)
    for idx in anchors:
        mask[idx] = False
    if mask.sum() == 0:
        return float("nan")
    return float((pred[mask] == true_labels[mask]).mean())

def save_result(name, data):
    """Save result JSON to results/<name>.json."""
    import json
    path = f"{RES_DIR}/{name}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved -> {path}")
