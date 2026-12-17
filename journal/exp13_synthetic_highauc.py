#!/usr/bin/env python3
"""
Experiment 13 - does r_PF count the components of the log-likelihood ratio
in the regime of the jet problem, or does the operator make it two?

Extends experiment 7 in three ways that a referee asked for.

1. Separation: the amplitude of the true log-likelihood ratio f is scaled so
   that the oracle AUC is about 0.95, as for b against light jets (exp07 ran
   at 0.77-0.85, where the potential is nearly flat).
2. Component shapes: besides the Hermite-like components of exp07
   (x1, x2^2-1, x3 x4), which are close to eigenfunctions of the operator's
   large-sample limit for Gaussian data, a second family uses components that
   are not (tanh(2 x1), |x2| - E|x2|, sin(2 x3) x4).
3. Controls on the operator: lambda_pi = 0 (no potential), lambda_pi = 0.1
   (the value the probe picks on jets), and lambda_pi = 0.1 with the potential
   shuffled over the landmarks (same values, no spatial structure).

The oracle participation rank is (sum v_i)^2 / sum v_i^2 over the variances
v_i of the independent components of f, i.e. the value r_PF would take if
each component sat in its own orbital. Nothing here is ATLAS data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="path to the DG-NPOR directory")
    p.add_argument("--landmarks", type=int, default=6000)
    p.add_argument("--eval", type=int, default=15000)
    p.add_argument("--dims", type=int, default=6)
    p.add_argument("--k-max", type=int, default=64)
    p.add_argument("--target-auc", type=float, default=0.95)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--output", default="outputs/exp13_synthetic_highauc")
    return p.parse_args(argv)


# each case: list of component functions of standardised z; f = scale * sum
HERMITE = [lambda z: z[:, 0],
           lambda z: (z[:, 1] ** 2 - 1.0) / np.sqrt(2.0),
           lambda z: z[:, 2] * z[:, 3]]
OTHER = [lambda z: np.tanh(2.0 * z[:, 0]) / 0.8,
         lambda z: (np.abs(z[:, 1]) - np.sqrt(2.0 / np.pi)) / 0.6,
         lambda z: np.sin(2.0 * z[:, 2]) * z[:, 3] / 0.7]
CASES = {
    "hermite_K1": HERMITE[:1], "hermite_K2": HERMITE[:2], "hermite_K3": HERMITE[:3],
    "other_K1": OTHER[:1], "other_K2": OTHER[:2], "other_K3": OTHER[:3],
}
OPERATORS = {"lambda0": (0.0, False), "lambda0.1": (0.1, False),
             "lambda0.1_shuffledV": (0.1, True)}


def components(case, z):
    return np.column_stack([c(z) for c in CASES[case]])


def calibrate_scale(case, dims, target, rng):
    """Amplitude s such that the oracle AUC of s*sum(components) is ~target."""
    z = rng.standard_normal((400_000, dims))
    g = components(case, z).sum(axis=1)
    u = rng.random(len(g))
    lo, hi = 0.1, 20.0
    for _ in range(30):
        s = 0.5 * (lo + hi)
        y = (u < 1.0 / (1.0 + np.exp(-s * g))).astype(int)
        if roc_auc_score(y, s * g) < target:
            lo = s
        else:
            hi = s
    comp = components(case, z) * s
    v = comp.var(axis=0)
    oracle_r = float(v.sum() ** 2 / np.sum(v ** 2))
    return s, oracle_r, v.round(3).tolist()


def sample(case, scale, n, dims, rng):
    stretch = np.linspace(1.0, 0.55, dims)
    z = rng.standard_normal((n, dims))
    f = scale * components(case, z).sum(axis=1)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-f))).astype(int)
    return z * stretch, y, f


def run(case, scale, op_name, seed, args, core):
    lam, shuffle = OPERATORS[op_name]
    rng = np.random.default_rng(seed)
    X_land, y_land, _ = sample(case, scale, args.landmarks, args.dims, rng)
    X_ev, y_ev, f_ev = sample(case, scale, args.eval, args.dims, rng)

    graph = core["build_self_tuning_graph"](X_land, n_neighbors=32, scale_neighbor=16)
    priors = core["class_priors"](y_land)
    posterior = core["leave_one_out_kernel_posterior"](graph.W, y_land, priors, lambda0=1.0)
    V = np.asarray(core["predictive_information_potential"](posterior, priors).V, float)
    if shuffle:
        V = np.random.default_rng(seed + 99).permutation(V)
    eig = core["solve_por_eigensystem"](graph.W, graph.degree, V, n_components=args.k_max,
                                        alpha=1.0, beta=lam, random_state=seed)
    phi = np.asarray(eig.phi, float)
    ev = np.asarray(eig.eigenvalues, float)

    D = np.asarray(graph.degree, float)
    field = core["prior_corrected_log_odds_field"](posterior, priors)
    mean = float(np.sum(D * field) / np.sum(D))
    centred = field - mean
    norm = np.sqrt(np.sum(D[:, None] * phi * phi, axis=0))
    alpha = (phi.T @ (D * centred)) / norm
    power = alpha ** 2
    total = float(np.sum(D * centred ** 2))
    q = power / power.sum()
    r_pf = float(1.0 / np.sum(q ** 2))
    order = np.argsort(-power, kind="stable")

    A, d = core["query_affinities_sparse"](graph, X_ev)
    post_ev = core["posterior_from_affinities"](A, y_land, priors, lambda0=1.0)
    V_ev = np.asarray(core["predictive_information_potential"](post_ev, priors).V, float)
    if shuffle:   # a shuffled potential has no value at new points: use its mean
        V_ev = np.full_like(V_ev, V.mean())
    Phi_ev, stable = core["extend_orbitals"](A, d, phi, ev, V_ev, alpha=1.0, beta=lam,
                                             denominator_floor=1e-5)
    Phi_ev = np.asarray(Phi_ev, float)
    root = np.sqrt(D)

    def auc_of(cols):
        cols = np.sort(np.asarray(cols))
        coef, *_ = np.linalg.lstsq(phi[:, cols] * root[:, None], centred * root, rcond=None)
        return float(roc_auc_score(y_ev, Phi_ev[:, cols] @ coef))

    K_round = max(1, int(round(r_pf)))
    return {
        "case": case, "operator": op_name, "seed": seed,
        "oracle_auc": float(roc_auc_score(y_ev, f_ev)),
        "r_PF": r_pf,
        "K_round": K_round,
        "kappa_top1": float(power[order[0]] / total),
        "kappa_top2": float(power[order[:2]].sum() / total),
        "kappa_64": float(power.sum() / total),
        "field_order_top4": " ".join(str(i + 1) for i in order[:4]),
        "auc_top1": auc_of(order[:1]),
        "auc_round_rPF": auc_of(order[:K_round]),
        "auc_top8": auc_of(order[:8]),
        "auc_all64": auc_of(np.arange(len(ev))),
    }


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, str(Path(args.repo).resolve() / "engines" / "dg_npor" / "src"))
    from por_core.graph import build_self_tuning_graph, query_affinities_sparse
    from por_core.information import (class_priors, leave_one_out_kernel_posterior,
                                      posterior_from_affinities,
                                      predictive_information_potential)
    from por_core.operator import solve_por_eigensystem
    from por_core.orbitals import extend_orbitals
    from por_core.predictive_field_dimension import prior_corrected_log_odds_field
    core = dict(locals())

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    scales = {}
    for case in CASES:
        s, r_or, v = calibrate_scale(case, args.dims, args.target_auc, np.random.default_rng(7))
        scales[case] = {"scale": s, "oracle_r": r_or, "component_variances": v}
        print(case, json.dumps(scales[case]), flush=True)
    json.dump(scales, open(out / "calibration.json", "w"), indent=2)

    rows = []
    for case in CASES:
        for op in OPERATORS:
            for seed in args.seeds:
                t0 = time.time()
                r = run(case, scales[case]["scale"], op, seed, args, core)
                r["oracle_r"] = scales[case]["oracle_r"]
                r["seconds"] = round(time.time() - t0, 1)
                rows.append(r)
                print(json.dumps(r), flush=True)
                pd.DataFrame(rows).to_csv(out / "TABLE_highauc_runs.csv", index=False)
    frame = pd.DataFrame(rows)
    agg = frame.groupby(["case", "operator"]).agg(
        oracle_auc=("oracle_auc", "mean"), oracle_r=("oracle_r", "first"),
        r_PF_mean=("r_PF", "mean"), r_PF_min=("r_PF", "min"), r_PF_max=("r_PF", "max"),
        K_round=("K_round", lambda x: " ".join(map(str, x))),
        auc_top1=("auc_top1", "mean"), auc_round=("auc_round_rPF", "mean"),
        auc_top8=("auc_top8", "mean"), auc_all64=("auc_all64", "mean"),
        kappa_top2=("kappa_top2", "mean"),
    ).reset_index()
    agg.to_csv(out / "TABLE_highauc_summary.csv", index=False)
    print(agg.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
