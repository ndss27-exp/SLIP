"""
The supervised baseline characterizes an attacker who can issue
labeled probe queries to the database. We run two budget levels:
  - 5 probes/class: matches Strategy B's anchor budget for fair comparison
  - 25 probes/class: 5x larger budget, characterizes "more capable" attacker

The attacker:
  1. Issues n_probe labeled queries (with known class labels).
  2. Observes their top-k IDs from the database.
  3. For each target query, computes Jaccard similarity to all probe
     queries' top-k lists.
  4. Predicts the target's class via 5-NN majority vote.

Probe queries are sampled DISJOINT from target queries (attacker
issues its own queries; doesn't reuse target indices).
"""
import sys
sys.path.insert(0, "slip")

import numpy as np
from _common import (
    DATASETS, load_dataset, topk_ids_batch, subsample_balanced,
    save_result
)
from attack import baseline_supervised

K = 100
M = 1000
N_PROBE_BUDGETS = [5, 25]
N_SEEDS = 5


def main():
    results = []
    for spec in DATASETS:
        print(f"\n=== {spec['name']} (C={spec['C']}) ===")
        db, q_full, q_lbl_full = load_dataset(spec["key"])

        per_dataset = {
            "dataset": spec["name"], "C": spec["C"], "k": K, "M": M,
            "by_probe_budget": {}
        }

        for n_probe in N_PROBE_BUDGETS:
            accs = []
            probe_sizes = []
            for seed in range(N_SEEDS):
                rng = np.random.default_rng(seed)

                # Sample target queries
                q_target, lbl_target = subsample_balanced(q_full, q_lbl_full, M, seed=seed)
                topk_target = topk_ids_batch(q_target, db, K)

                # Recover target indices to keep probe disjoint
                target_indices_set = set()
                rng_t = np.random.default_rng(seed)
                classes = np.unique(q_lbl_full[q_lbl_full >= 0])
                per_class = M // len(classes)
                for c in classes:
                    idxs_c = np.where(q_lbl_full == c)[0]
                    chosen_t = rng_t.choice(idxs_c, size=min(per_class, len(idxs_c)),
                                             replace=False)
                    target_indices_set.update(chosen_t.tolist())

                # Sample probe queries DISJOINT from targets
                probe_indices = []
                for c in classes:
                    idxs_c = np.where(q_lbl_full == c)[0]
                    available = np.array([i for i in idxs_c if int(i) not in target_indices_set])
                    if len(available) == 0:
                        available = idxs_c  # allow overlap and warn
                        print(f"  WARNING: class {c} has no disjoint probe samples")
                    n_take = min(n_probe, len(available))
                    chosen = rng.choice(available, size=n_take, replace=False)
                    probe_indices.extend(chosen)
                probe_indices = np.array(probe_indices)
                q_probe = q_full[probe_indices]
                lbl_probe = q_lbl_full[probe_indices]
                topk_probe = topk_ids_batch(q_probe, db, K)

                pred = baseline_supervised(topk_target, topk_probe, lbl_probe)
                acc = float((pred == lbl_target).mean())
                accs.append(acc)
                probe_sizes.append(len(probe_indices))

            per_dataset["by_probe_budget"][n_probe] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "all": accs,
                "probe_sizes": probe_sizes,
            }
            print(f"  {n_probe:>2} probes/class (total ~{int(np.mean(probe_sizes))}): "
                  f"{np.mean(accs):.3f} ± {np.std(accs):.3f}")

        results.append(per_dataset)

    save_result("e12_baseline", results)


if __name__ == "__main__":
    main()