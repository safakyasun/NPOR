#!/usr/bin/env python3
"""
Experiment 8 - how much do NPOR results depend on its graph settings,
compared with a plain kNN classifier given the same settings?

The frozen 48-d geometry u(x) is kept; only the graph/operator stage is
rebuilt.  Three scans, one setting changed at a time (others at the paper
values k = 32, landmarks = the model's 6000, lambda_pi = 0.1):

    k          : 16, 32, 64, 128          (sigma from neighbour k/2)
    landmarks  : 2000, 6000, 12000, all   (class-stratified subsets of the
                                           fit split, which has labels)
    lambda_pi  : 0, 0.05, 0.1, 0.25, 0.5, 1

For every configuration, on the evaluation split:

    r_PF                    participation rank of the landmark field
    npor_field_top          spectral formula on the round(r_PF) orbitals with
                            the largest field power (at least 1)
    npor_prefix_ceil        spectral formula on the first ceil(r_PF) orbitals
    npor_all64              spectral formula on all computed orbitals
    knn_same                distance-weighted kNN, same reference jets, same k
                            (lambda_pi does not exist for kNN)

The quantity of interest is the spread (max - min) of each method's AUC
along each scan.  Development roles only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

from npor_journal.orbital_io import FrozenNPOR, TEST_ROLE


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--fit-role", default="derivative_gate")
    p.add_argument("--eval-role", default="wp_validation")
    p.add_argument("--k-max", type=int, default=64)
    p.add_argument("--k-values", type=int, nargs="+", default=[16, 32, 64, 128])
    p.add_argument("--landmark-values", type=int, nargs="+", default=[2000, 6000, 12000, -1])
    p.add_argument("--lambda-values", type=float, nargs="+",
                   default=[0.0, 0.05, 0.1, 0.25, 0.5, 1.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp08_sensitivity")
    return p.parse_args(argv)


def stratified_subset(y, n, rng):
    if n < 0 or n >= len(y):
        return np.arange(len(y))
    idx = []
    for c in np.unique(y):
        members = np.flatnonzero(y == c)
        take = int(round(n * len(members) / len(y)))
        idx.append(rng.choice(members, size=take, replace=False))
    return np.sort(np.concatenate(idx))


def run_config(X_land, y_land, U_ev, y_ev, k, lam, k_max, seed):
    from por_core.graph import build_self_tuning_graph, query_affinities_sparse
    from por_core.information import (class_priors, leave_one_out_kernel_posterior,
                                      posterior_from_affinities,
                                      predictive_information_potential)
    from por_core.operator import solve_por_eigensystem
    from por_core.orbitals import extend_orbitals
    from por_core.predictive_field_dimension import (prior_corrected_log_odds_field,
                                                     select_predictive_field_dimension)

    t0 = time.time()
    graph = build_self_tuning_graph(X_land, n_neighbors=k, scale_neighbor=max(2, k // 2))
    priors = class_priors(y_land)
    posterior = leave_one_out_kernel_posterior(graph.W, y_land, priors, lambda0=1.0)
    V = predictive_information_potential(posterior, priors).V
    eig = solve_por_eigensystem(graph.W, graph.degree, V, n_components=k_max,
                                alpha=1.0, beta=lam, random_state=seed)
    phi = np.asarray(eig.phi, float); lamb = np.asarray(eig.eigenvalues, float)
    sel = select_predictive_field_dimension(
        phi=phi, eigenvalues=lamb, degree=graph.degree, posterior=posterior,
        priors=priors, checkpoints=(16, 32, k_max), k_min=2,
        bootstrap_repetitions=0, random_state=seed)
    r_pf = float(sel.participation_rank)

    D = np.asarray(graph.degree, float)
    field = prior_corrected_log_odds_field(posterior, priors)
    mean = float(np.sum(D * field) / D.sum()); centred = field - mean
    norm = np.sqrt(np.sum(D[:, None] * phi * phi, axis=0))
    power = ((phi.T @ (D * centred)) / norm) ** 2

    A, d = query_affinities_sparse(graph, U_ev)
    post_ev = posterior_from_affinities(A, y_land, priors, lambda0=1.0)
    V_ev = predictive_information_potential(post_ev, priors).V
    Phi_ev, stable = extend_orbitals(A, d, phi, lamb, V_ev, alpha=1.0, beta=lam,
                                     denominator_floor=1e-5)
    Phi_ev = np.asarray(Phi_ev, float)
    usable = len(lamb) if np.all(stable) else int(np.argmin(stable))
    root = np.sqrt(D)

    def formula(cols):
        coef, *_ = np.linalg.lstsq(phi[:, cols] * root[:, None], centred * root, rcond=None)
        return roc_auc_score(y_ev, Phi_ev[:, cols] @ coef)

    k_top = max(1, int(round(r_pf)))
    top = np.sort(np.argsort(-power[:usable], kind="stable")[:k_top])
    prefix = np.arange(min(usable, int(np.ceil(r_pf - 1e-12))))
    knn = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(X_land, y_land)
    p_knn = knn.predict_proba(U_ev)[:, int(np.flatnonzero(knn.classes_ == 1)[0])]
    return {
        "r_PF": r_pf, "K_rule_repo": int(sel.selected_k),
        "top_orbitals": " ".join(str(c + 1) for c in top),
        "auc_npor_field_top": formula(top),
        "auc_npor_prefix_ceil": formula(prefix),
        "auc_npor_all64": formula(np.arange(usable)),
        "auc_local_field": roc_auc_score(y_ev, np.log(post_ev[:, 1]) - np.log(post_ev[:, 0])),
        "auc_knn_same": roc_auc_score(y_ev, p_knn),
        "seconds": time.time() - t0,
    }


def main(argv=None):
    args = parse_args(argv)
    if TEST_ROLE in (args.fit_role, args.eval_role):
        raise SystemExit("exp08 is a development experiment.")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    core = frozen.model.core_
    X_model = np.asarray(core.base.graph.X, float)
    y_model = np.asarray(core.base.y, int)
    U_fit, y_fit, ev_fit, _ = frozen.geometry(args.fit_role, args.cache)
    U_ev, y_ev, ev_ev, _ = frozen.geometry(args.eval_role, args.cache)
    if np.intersect1d(ev_fit, ev_ev).size:
        raise RuntimeError("Fit and evaluation roles share events.")

    rows = []

    def record(scan, value, X, y, k, lam):
        r = run_config(X, y, U_ev, y_ev, k, lam, args.k_max, args.seed)
        r.update({"scan": scan, "value": value, "landmarks": len(y), "k": k,
                  "lambda_pi": lam})
        rows.append(r)
        print(json.dumps({key: (round(v, 4) if isinstance(v, float) else v)
                          for key, v in r.items()}), flush=True)
        pd.DataFrame(rows).to_csv(out / "TABLE_sensitivity.csv", index=False)

    for k in args.k_values:
        record("k", k, X_model, y_model, k, 0.1)
    for n in args.landmark_values:
        idx = stratified_subset(y_fit, n, rng)
        record("landmarks", len(idx), U_fit[idx], y_fit[idx], 32, 0.1)
    for lam in args.lambda_values:
        record("lambda_pi", lam, X_model, y_model, 32, lam)

    table = pd.DataFrame(rows)
    spread = []
    for scan, sub in table.groupby("scan"):
        entry = {"scan": scan}
        for col in ("auc_npor_field_top", "auc_npor_prefix_ceil", "auc_npor_all64",
                    "auc_local_field", "auc_knn_same", "r_PF"):
            entry[col + "_spread"] = float(sub[col].max() - sub[col].min())
        spread.append(entry)
    spread = pd.DataFrame(spread)
    spread.to_csv(out / "TABLE_spread.csv", index=False)
    show = ["scan", "value", "r_PF", "top_orbitals", "auc_npor_field_top",
            "auc_npor_prefix_ceil", "auc_npor_all64", "auc_local_field", "auc_knn_same"]
    print(table[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(spread.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
