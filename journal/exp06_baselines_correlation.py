#!/usr/bin/env python3
"""
Experiment 6 - does the spectral structure add anything over plain neighbours,
and is orbital 2 the same decision as a logistic regression?

Scores on the evaluation split (default wp_validation):

  npor_orbital1, npor_orbital2   single raw orbitals (sign fixed so b is high)
  npor_formula_K2, _K3           zero-parameter spectral formula (exp05)
  knn_field_landmarks            NPOR's own self-tuning kernel average over
                                 the 6000 landmarks: the class field that the
                                 potential is built from, evaluated at the jet
  knn_landmarks_k{32,64,128}     plain distance-weighted kNN on the landmarks
  knn_fitset_k64                 plain kNN on the (larger) fit split, to see
                                 whether more reference jets help
  logistic_geometry              logistic regression on the full 48-d u(x)

For every score: AUC and light rejection at the standard working points, and
the paired event-bootstrap AUC difference to npor_formula_K2.

Spearman rank correlations between the scores, overall and within each
class.  Within-class values matter: the overall value is dominated by the
b/light separation that every good score shares.

Uses the cached geometry from exp03/exp05; development roles only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from npor_journal.orbital_io import FrozenNPOR, TEST_ROLE
from npor_journal import wp
from exp05_dimension_optimum import (WeightedAUC, event_weights, field_spectrum,
                                     formula_coefficients)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--fit-role", default="derivative_gate")
    p.add_argument("--eval-role", default="wp_validation")
    p.add_argument("--bootstrap", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp06_baselines_correlation")
    return p.parse_args(argv)


def b_probability(classifier, X):
    column = int(np.flatnonzero(classifier.classes_ == 1)[0])
    return classifier.predict_proba(X)[:, column]


def main(argv=None):
    args = parse_args(argv)
    if TEST_ROLE in (args.fit_role, args.eval_role):
        raise SystemExit("exp06 is a development experiment; the locked test "
                         "is not used here.")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    model = frozen.model
    core = model.core_
    from por_core.working_point_scan import extend_frozen_orbitals
    from por_core.graph import query_affinities_sparse
    from por_core.information import posterior_from_affinities

    U_fit, y_fit, ev_fit, _ = frozen.geometry(args.fit_role, args.cache)
    U_ev, y_ev, ev_ev, _ = frozen.geometry(args.eval_role, args.cache)
    if np.intersect1d(ev_fit, ev_ev).size:
        raise RuntimeError("Fit and evaluation roles share events.")

    graph = core.base.graph
    X_land = np.asarray(graph.X, float)
    y_land = np.asarray(core.base.y, int)
    print(f"landmarks {len(X_land)}, graph k {graph.n_neighbors}, "
          f"fit {len(y_fit)}, eval {len(y_ev)}", flush=True)

    # --- NPOR scores -------------------------------------------------------
    Phi_ev, _ = extend_frozen_orbitals(model, U_ev, 3)
    spectrum, landmark = field_spectrum(model)
    scores = {}
    for k in (0, 1):
        s = Phi_ev[:, k] * np.sign(spectrum["alpha"].iloc[k])   # b high
        scores[f"npor_orbital{k + 1}"] = s
    for K in (2, 3):
        cols = np.arange(K)
        coef, _ = formula_coefficients(landmark, cols)
        scores[f"npor_formula_K{K}"] = Phi_ev[:, cols] @ coef + landmark["mean"]

    # --- neighbour baselines ----------------------------------------------
    A, _ = query_affinities_sparse(graph, U_ev)
    post = posterior_from_affinities(A, y_land, core.base.priors,
                                     lambda0=float(getattr(model, "lambda0", 1.0)))
    scores["knn_field_landmarks"] = np.log(post[:, 1]) - np.log(post[:, 0])
    for k in (32, 64, 128):
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(X_land, y_land)
        scores[f"knn_landmarks_k{k}"] = b_probability(knn, U_ev)
    knn = KNeighborsClassifier(n_neighbors=64, weights="distance").fit(U_fit, y_fit)
    scores["knn_fitset_k64"] = b_probability(knn, U_ev)

    # --- logistic on the full geometry ------------------------------------
    scaler = StandardScaler().fit(U_fit)
    logit = LogisticRegression(max_iter=5000).fit(scaler.transform(U_fit), y_fit)
    scores["logistic_geometry"] = logit.decision_function(scaler.transform(U_ev))
    print(f"scores ready ({time.time() - start:.0f}s)", flush=True)

    # --- performance and paired bootstrap ---------------------------------
    table = wp.table(y_ev, scores)
    reference = "npor_formula_K2"
    aucs = {name: WeightedAUC(s, y_ev) for name, s in scores.items()}
    names = list(scores)
    draws = np.empty((args.bootstrap, len(names)))
    for b, w in enumerate(event_weights(ev_ev, args.bootstrap, args.seed)):
        for j, name in enumerate(names):
            draws[b, j] = aucs[name](w)
    ref = draws[:, names.index(reference)]
    rows = []
    for j, name in enumerate(names):
        diff = draws[:, j] - ref
        rows.append({"method": name,
                     "delta_auc_vs_formula_K2": float(np.mean(diff)),
                     "ci95_low": float(np.percentile(diff, 2.5)),
                     "ci95_high": float(np.percentile(diff, 97.5))})
    table = table.merge(pd.DataFrame(rows), on="method")
    table.to_csv(out / "TABLE_baselines.csv", index=False)

    # --- rank correlations -------------------------------------------------
    corr_names = ["npor_orbital1", "npor_orbital2", "npor_formula_K2",
                  "npor_formula_K3", "knn_field_landmarks", "knn_landmarks_k64",
                  "logistic_geometry"]
    matrices = {}
    for label, mask in (("all", np.ones(len(y_ev), bool)),
                        ("b_jets", y_ev == 1), ("light_jets", y_ev == 0)):
        data = np.column_stack([scores[n][mask] for n in corr_names])
        rho = spearmanr(data).correlation
        frame = pd.DataFrame(rho, index=corr_names, columns=corr_names)
        frame.to_csv(out / f"spearman_{label}.csv")
        matrices[label] = frame

    summary = {
        "landmarks": int(len(X_land)),
        "eval_jets": int(len(y_ev)),
        "bootstrap_replicates": int(args.bootstrap),
        "spearman_orbital2_vs_logistic": {
            k: float(m.loc["npor_orbital2", "logistic_geometry"])
            for k, m in matrices.items()},
        "spearman_formulaK2_vs_knn_field": {
            k: float(m.loc["npor_formula_K2", "knn_field_landmarks"])
            for k, m in matrices.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    cols = ["method", "auc", "delta_auc_vs_formula_K2", "ci95_low", "ci95_high",
            "R60", "R70", "R77", "R85"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for label, frame in matrices.items():
        print(f"\nSpearman ({label}):")
        print(frame.to_string(float_format=lambda v: f"{v:+.3f}"))
    print(json.dumps(summary, indent=2))
    print(f"written to {out}  ({time.time() - start:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
