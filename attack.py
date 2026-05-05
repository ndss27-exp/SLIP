"""
The SLIP attack pipeline.

Three steps:
  1. Build shadow graph from observed top-k ID lists.
  2. Recover semantic groups via spectral clustering.
  3. Assign labels:
     - Strategy A: distribution matching against class-size prior.
     - Strategy B: label propagation from anchors.

Baseline: supervised classifier trained on attacker's own queries to B.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment


# ============================================================
# STEP 1: SHADOW GRAPH
# ============================================================
def build_shadow_graph(topk_lists, similarity="jaccard"):
    """
    Build M x M shadow graph from a list of top-k ID sets.

    Args:
      topk_lists: array (M, k) of returned IDs per query.
      similarity: 'jaccard' or 'overlap_coef' or 'cosine_count'.

    Returns:
      W: dense numpy (M, M) symmetric matrix, W[i,i] = 0.
    """
    M, k = topk_lists.shape
    sets = [set(row.tolist()) for row in topk_lists]

    W = np.zeros((M, M), dtype=np.float32)
    if similarity == "jaccard":
        for i in range(M):
            si = sets[i]
            for j in range(i + 1, M):
                sj = sets[j]
                inter = len(si & sj)
                union = len(si | sj)
                w = inter / union if union > 0 else 0.0
                W[i, j] = W[j, i] = w
    elif similarity == "overlap_coef":
        for i in range(M):
            si = sets[i]
            for j in range(i + 1, M):
                sj = sets[j]
                inter = len(si & sj)
                w = inter / min(len(si), len(sj)) if min(len(si), len(sj)) > 0 else 0.0
                W[i, j] = W[j, i] = w
    elif similarity == "intersection":
        # Raw intersection count, normalized by k
        for i in range(M):
            si = sets[i]
            for j in range(i + 1, M):
                inter = len(si & sets[j])
                w = inter / k
                W[i, j] = W[j, i] = w
    else:
        raise ValueError(f"Unknown similarity: {similarity}")

    return W


# ============================================================
# STEP 2: SPECTRAL CLUSTERING
# ============================================================
def normalized_laplacian_eigenvecs(W, n_components):
    """Return top-n eigenvectors of the normalized Laplacian (smallest eigvals)."""
    d = W.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(d + 1e-9)
    # L_sym = I - D^-1/2 W D^-1/2
    # Equivalently: do eigendecomp of D^-1/2 W D^-1/2, take TOP eigvecs
    W_norm = (W * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    M = W_norm.shape[0]
    # Use partial eigsh on sparse for speed
    if M > 500:
        W_sparse = csr_matrix(W_norm)
        vals, vecs = eigsh(W_sparse, k=n_components, which="LA")
    else:
        vals, vecs = np.linalg.eigh(W_norm)
        vecs = vecs[:, -n_components:]
        vals = vals[-n_components:]
    # Row-normalize for spectral clustering
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    return vecs / norms, vals


def spectral_cluster(W, n_clusters, seed=42):
    """
    Spectral clustering on shadow graph.
    Returns array of cluster labels in {0, ..., n_clusters-1}.
    """
    embed, _ = normalized_laplacian_eigenvecs(W, n_clusters)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    return km.fit_predict(embed)


def estimate_n_clusters(W, max_C=50):
    """Estimate C via spectral gap.

    The largest eigenvalue of the normalized adjacency is always close to 1
    (corresponding to the trivial dominant connected-component eigenvector);
    the relevant spectral gap for cluster recovery is between eigenvalues
    {2, ..., C} (all near 1, indicating cluster structure) and {C+1, ...}
    (smaller, indicating noise).

    We search for the largest gap among indices >= 1 (i.e., starting from
    the gap between the 2nd and 3rd eigenvalues), and return the index
    of that gap + 1 as the estimated number of clusters.
    """
    M = W.shape[0]
    n = min(max_C + 5, M - 1)
    _, vals = normalized_laplacian_eigenvecs(W, n)
    # Sort descending
    vals = np.sort(vals)[::-1]
    # Spectral gaps between consecutive eigenvalues
    gaps = np.abs(np.diff(vals[:max_C + 1]))
    # Skip the first gap (between rank 0 and 1) -- this is the trivial
    # dominant-component gap and not informative about cluster count.
    # Search gaps from index 1 onward.
    if len(gaps) <= 1:
        return 2
    # +1 because we offset start, +1 because gap at index i is between
    # ranks i and i+1, and the cluster count is the index of the lower
    # eigenvalue (so rank i+1, i.e., i+1 clusters when 1-indexed = i+1).
    # Actually: argmax over gaps[1:] returns idx where vals[idx+1] - vals[idx+2]
    # is largest. Cluster count = idx+2 (since we have eigenvalues 0..idx+1
    # all "in cluster" and idx+2 is the first "out").
    relevant_gaps = gaps[1:]
    best_idx = int(np.argmax(relevant_gaps)) + 1  # +1 to account for skipped first gap
    # best_idx is the index in `gaps`, gap at index i = vals[i] - vals[i+1]
    # The cluster count is i+1 (number of eigenvalues at or above the gap)
    return best_idx + 1


# ============================================================
# STEP 3a: STRATEGY A (distribution matching)
# ============================================================
def strategy_a(cluster_labels, prior, true_labels=None, seed=42):
    """
    Match cluster IDs to class IDs using cluster-size <-> prior matching.

    Hungarian tie-breaking under (near-)uniform priors is randomized via
    a small noise perturbation, so multi-seed average reflects the true
    expected accuracy 1/C in the symmetric case.

    Args:
      cluster_labels: (M,) array, output of spectral clustering.
      prior: (C,) array, the attacker's class-size prior pi.
      true_labels: (M,) optional, for accuracy computation only.
      seed: random seed for tie-breaking perturbation.

    Returns:
      predicted_labels: (M,) recovered semantic labels.
      cluster_to_class: dict mapping cluster_id -> class_id.
    """
    rng = np.random.default_rng(seed)
    C = len(prior)
    cluster_sizes = np.array([np.sum(cluster_labels == c) for c in range(C)])
    cluster_sizes = cluster_sizes / cluster_sizes.sum()

    # Hungarian: match cluster sizes to prior, minimizing |size - prior|.
    # Add tiny random noise to break ties, otherwise uniform prior gives
    # deterministic identity mapping (artificially 0% accuracy in uniform case).
    cost = np.abs(cluster_sizes[:, None] - prior[None, :])
    cost = cost + rng.uniform(0, 1e-9, size=cost.shape)
    row_ind, col_ind = linear_sum_assignment(cost)
    cluster_to_class = {int(r): int(c) for r, c in zip(row_ind, col_ind)}

    predicted = np.array([cluster_to_class[c] for c in cluster_labels])
    return predicted, cluster_to_class


# ============================================================
# STEP 3b: STRATEGY B (label propagation from anchors)
# ============================================================
def strategy_b(W, anchors, n_classes, alpha=0.99, max_iter=200, tol=1e-4):
    """
    Label propagation on shadow graph from a small anchor set.

    Args:
      W: (M, M) shadow graph.
      anchors: dict {query_idx: class_label}.
      n_classes: total #classes.
      alpha: propagation strength in (0,1). Higher = trust graph more.

    Returns:
      predicted_labels: (M,) for ALL queries.
    """
    M = W.shape[0]
    Y = np.zeros((M, n_classes), dtype=np.float32)
    for idx, lbl in anchors.items():
        Y[idx, lbl] = 1.0

    # Normalize: D^-1/2 W D^-1/2
    d = W.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(d + 1e-9)
    S = (W * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]

    # Iterate F = alpha * S F + (1-alpha) Y
    F = Y.copy()
    for _ in range(max_iter):
        F_new = alpha * (S @ F) + (1 - alpha) * Y
        if np.linalg.norm(F_new - F) < tol:
            F = F_new
            break
        F = F_new

    return np.argmax(F, axis=1)


# ============================================================
# BASELINE: supervised classifier trained on attacker's own queries
# ============================================================
def baseline_supervised(topk_lists, train_topk_lists, train_labels):
    """
    Baseline: attacker has labeled query/ID-list pairs from its own queries
    to B. Train a kNN classifier on Jaccard similarity to predict labels.

    Args:
      topk_lists: target queries' top-k IDs.
      train_topk_lists: attacker's labeled query top-k IDs.
      train_labels: their known labels.

    Returns:
      predicted_labels: (M,)
    """
    n_test = len(topk_lists)
    n_train = len(train_topk_lists)
    test_sets = [set(row.tolist()) for row in topk_lists]
    train_sets = [set(row.tolist()) for row in train_topk_lists]

    preds = np.empty(n_test, dtype=np.int64)
    for i in range(n_test):
        sims = np.array([
            len(test_sets[i] & train_sets[j]) / max(1, len(test_sets[i] | train_sets[j]))
            for j in range(n_train)
        ])
        # Predict by 5-NN majority vote
        top5 = np.argsort(-sims)[:5]
        preds[i] = np.bincount(train_labels[top5]).argmax()
    return preds


# ============================================================
# EVALUATION
# ============================================================
def cluster_purity(predicted, true_labels):
    """Best permutation accuracy via Hungarian matching."""
    C = max(predicted.max(), true_labels.max()) + 1
    cm = np.zeros((C, C), dtype=int)
    for p, t in zip(predicted, true_labels):
        cm[p, t] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    return cm[row_ind, col_ind].sum() / len(predicted)


def label_accuracy(predicted, true_labels):
    """Direct (non-permuted) accuracy."""
    return float((predicted == true_labels).mean())


# ============================================================
# END-TO-END ATTACK
# ============================================================
def slip_attack(
    topk_lists,
    true_labels,
    n_classes=None,
    strategy="A",
    prior=None,
    anchors_per_class=5,
    seed=42,
):
    """
    Run the full SLIP attack.

    Args:
      topk_lists: (M, k) returned IDs per query.
      true_labels: (M,) ground truth (for evaluation only).
      n_classes: known C, or None to estimate.
      strategy: 'A' or 'B'.
      prior: (C,) class-size prior for Strategy A.
      anchors_per_class: number of anchors per class for Strategy B.
      seed: random seed.

    Returns:
      result dict with attack accuracy.
    """
    rng = np.random.default_rng(seed)

    # Step 1
    W = build_shadow_graph(topk_lists, similarity="jaccard")

    # Step 2
    if n_classes is None:
        C = estimate_n_clusters(W)
    else:
        C = n_classes

    cluster_labels = spectral_cluster(W, n_clusters=C, seed=seed)
    cluster_acc = cluster_purity(cluster_labels, true_labels)

    # Step 3
    if strategy == "A":
        if prior is None:
            # Default: uniform prior (worst case for Strategy A)
            prior = np.ones(C) / C
        predicted, mapping = strategy_a(cluster_labels, prior, true_labels)
        method_acc = label_accuracy(predicted, true_labels)
    elif strategy == "B":
        # Sample anchors per class
        anchors = {}
        for c in np.unique(true_labels):
            if c < 0:
                continue
            idxs_c = np.where(true_labels == c)[0]
            chosen = rng.choice(idxs_c, size=min(anchors_per_class, len(idxs_c)), replace=False)
            for idx in chosen:
                anchors[int(idx)] = int(c)
        predicted = strategy_b(W, anchors, n_classes=C)
        method_acc = label_accuracy(predicted, true_labels)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return {
        "n_classes_used": C,
        "cluster_purity": cluster_acc,
        "method_accuracy": method_acc,
        "strategy": strategy,
    }


if __name__ == "__main__":
    # Self-test on synthetic data
    print("=== Self-test on synthetic GMM ===")
    rng = np.random.default_rng(0)
    C = 5
    d = 64
    db_per_class = 100
    q_per_class = 30

    means = rng.standard_normal((C, d))
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    means *= 2.5

    def gen(n):
        X, lbl = [], []
        for c in range(C):
            pts = means[c] + rng.standard_normal((n, d)) * 0.5
            X.append(pts)
            lbl.extend([c] * n)
        X = np.vstack(X)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        return X.astype(np.float32), np.array(lbl)

    db, _ = gen(db_per_class)
    q, q_lbl = gen(q_per_class)
    sims = q @ db.T
    topk = np.argsort(-sims, axis=1)[:, :15]

    print("\n--- Strategy A (uniform prior, balanced workload) ---")
    res = slip_attack(topk, q_lbl, n_classes=C, strategy="A",
                      prior=np.ones(C)/C)
    print(res)

    print("\n--- Strategy A (true Zipf-ish prior) ---")
    true_prior = np.array([np.sum(q_lbl == c) for c in range(C)]) / len(q_lbl)
    res = slip_attack(topk, q_lbl, n_classes=C, strategy="A", prior=true_prior)
    print(res)

    print("\n--- Strategy B (5 anchors per class) ---")
    res = slip_attack(topk, q_lbl, n_classes=C, strategy="B", anchors_per_class=5)
    print(res)

    print("\n--- Strategy B (1 anchor per class) ---")
    res = slip_attack(topk, q_lbl, n_classes=C, strategy="B", anchors_per_class=1)
    print(res)