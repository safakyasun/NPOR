#!/usr/bin/env python3
"""
Experiment 7 - can the NPOR measurement return more than one dimension?

Synthetic cases with a KNOWN log-likelihood ratio.  All points come from the
same Gaussian; the label is drawn as Bernoulli(sigmoid(f(x))), so that
log p(x|b) - log p(x|light) = f(x) + const exactly.  The number of
independent smooth components of f is set by construction:

    K1:  f = a x1
    K2:  f = a x1 + b (x2^2 - 1)
    K3:  f = a x1 + b (x2^2 - 1) + c x3 x4

For each case the NPOR core of the repository (same graph, field, potential,
operator and extension, lambda_pi = 0.1) is run on 6000 landmarks, and on
independent evaluation points we record

    r_PF and K_rule        the repository's own selection
    kappa_K                absolute captured fraction of the landmark field
    AUC(K)                 zero-parameter spectral formula, field-power order
                           and eigenvalue order
    K_opt                  smallest K whose AUC is within one Hanley-McNeil
                           standard error of the best K
    oracle AUC             AUC of the true f

The geometry is anisotropic (decreasing variances) so that the graph
eigenvalues are not degenerate.  Nothing here is ATLAS data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="path to the DG-NPOR directory")
    p.add_argument("--landmarks", type=int, default=6000)
    p.add_argument("--eval", type=int, default=25000)
    p.add_argument("--dims", type=int, default=6)
    p.add_argument("--k-max", type=int, default=64)
    p.add_argument("--lambda-pi", type=float, default=0.1)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--output", default="outputs/exp07_synthetic_validation")
    return p.parse_args(argv)


CASES = {
    "K1": lambda x: 1.2 * x[:, 0],
    "K2": lambda x: 1.2 * x[:, 0] + 0.85 * (x[:, 1] ** 2 - 1.0),
    "K3": lambda x: 1.2 * x[:, 0] + 0.85 * (x[:, 1] ** 2 - 1.0) + 1.2 * x[:, 2] * x[:, 3],
}


def sample(case, n, dims, rng):
    scales = np.linspace(1.0, 0.55, dims)          # anisotropic: breaks degeneracy
    z = rng.standard_normal((n, dims))
    f = CASES[case](z)                              # f defined on standardised z
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-f))).astype(int)
    return z * scales, y, f


def hanley_mcneil_se(auc, n_pos, n_neg):
    q1 = auc / (2 - auc); q2 = 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2)
           + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return float(np.sqrt(max(var, 0.0)))


def run_case(case, seed, args, core):
    rng = np.random.default_rng(seed)
    X_land, y_land, _ = sample(case, args.landmarks, args.dims, rng)
    X_ev, y_ev, f_ev = sample(case, args.eval, args.dims, rng)

    graph = core["build_self_tuning_graph"](X_land, n_neighbors=32, scale_neighbor=16)
    priors = core["class_priors"](y_land)
    posterior = core["leave_one_out_kernel_posterior"](graph.W, y_land, priors, lambda0=1.0)
    V = core["predictive_information_potential"](posterior, priors).V
    eig = core["solve_por_eigensystem"](graph.W, graph.degree, V, n_components=args.k_max,
                                        alpha=1.0, beta=args.lambda_pi, random_state=seed)
    phi = np.asarray(eig.phi, float); lam = np.asarray(eig.eigenvalues, float)

    selection = core["select_predictive_field_dimension"](
        phi=phi, eigenvalues=lam, degree=graph.degree, posterior=posterior,
        priors=priors, checkpoints=(16, 32, args.k_max), k_min=2,
        bootstrap_repetitions=0, random_state=seed)

    # landmark field spectrum (absolute kappa by Parseval)
    D = np.asarray(graph.degree, float)
    field = core["prior_corrected_log_odds_field"](posterior, priors)
    mean = float(np.sum(D * field) / np.sum(D)); centred = field - mean
    norm = np.sqrt(np.sum(D[:, None] * phi * phi, axis=0))
    alpha = (phi.T @ (D * centred)) / norm
    power = alpha ** 2; total = float(np.sum(D * centred ** 2))

    # extension to evaluation points
    A, d = core["query_affinities_sparse"](graph, X_ev)
    post_ev = core["posterior_from_affinities"](A, y_land, priors, lambda0=1.0)
    V_ev = core["predictive_information_potential"](post_ev, priors).V
    Phi_ev, stable = core["extend_orbitals"](A, d, phi, lam, V_ev, alpha=1.0,
                                             beta=args.lambda_pi, denominator_floor=1e-5)
    Phi_ev = np.asarray(Phi_ev, float)
    usable = int(np.argmin(stable)) if not np.all(stable) else len(lam)

    orders = {"field": np.argsort(-power[:usable], kind="stable"),
              "eigen": np.arange(usable)}
    root = np.sqrt(D)
    n_pos, n_neg = int(y_ev.sum()), int(len(y_ev) - y_ev.sum())
    rows = []
    for name, order in orders.items():
        for K in range(1, min(16, usable) + 1):
            cols = np.sort(order[:K])
            coef, *_ = np.linalg.lstsq(phi[:, cols] * root[:, None], centred * root,
                                       rcond=None)
            score = Phi_ev[:, cols] @ coef
            rows.append({"case": case, "seed": seed, "order": name, "K": K,
                         "orbitals": " ".join(str(c + 1) for c in cols),
                         "kappa_of_set": float(power[cols].sum() / total),
                         "auc": roc_auc_score(y_ev, score)})
    scan = pd.DataFrame(rows)

    result = {"case": case, "seed": seed,
              "oracle_auc": roc_auc_score(y_ev, f_ev),
              "r_PF": float(selection.participation_rank),
              "K_rule": int(selection.selected_k),
              "kappa_prefix": (np.cumsum(power) / total)[:8].round(4).tolist(),
              "field_order_top5": (orders["field"][:5] + 1).tolist()}
    for name in orders:
        sub = scan[scan["order"] == name]
        best = sub["auc"].max()
        se = hanley_mcneil_se(best, n_pos, n_neg)
        result[f"best_auc_{name}"] = float(best)
        result[f"K_opt_{name}"] = int(sub.loc[sub["auc"] >= best - se, "K"].min())
        kap = sub.sort_values("K")["kappa_of_set"].to_numpy()
        hit = np.flatnonzero(kap >= 0.9)
        result[f"K_kappa90_{name}"] = int(hit[0] + 1) if hit.size else None
    return result, scan


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, str(Path(args.repo).resolve() / "engines" / "dg_npor" / "src"))
    from por_core.graph import build_self_tuning_graph, query_affinities_sparse
    from por_core.information import (class_priors, leave_one_out_kernel_posterior,
                                      posterior_from_affinities,
                                      predictive_information_potential)
    from por_core.operator import solve_por_eigensystem
    from por_core.orbitals import extend_orbitals
    from por_core.predictive_field_dimension import (select_predictive_field_dimension,
                                                     prior_corrected_log_odds_field)
    core = dict(locals())

    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    results, scans = [], []
    for case in CASES:
        for seed in args.seeds:
            r, s = run_case(case, seed, args, core)
            results.append(r); scans.append(s)
            print(json.dumps(r), flush=True)
    summary = pd.DataFrame(results)
    summary.to_csv(out / "TABLE_synthetic_summary.csv", index=False)
    pd.concat(scans).to_csv(out / "TABLE_synthetic_scan.csv", index=False)
    cols = ["case", "seed", "oracle_auc", "r_PF", "K_rule", "K_opt_field",
            "K_opt_eigen", "K_kappa90_field", "K_kappa90_eigen",
            "best_auc_field", "field_order_top5"]
    print(summary[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
