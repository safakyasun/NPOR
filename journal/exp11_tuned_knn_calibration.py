#!/usr/bin/env python3
"""
Experiment 11 - what does NPOR's insensitivity to its settings buy against a
kNN classifier whose k is tuned the standard way?

1. Tuned kNN: k is chosen by 5-fold cross-validation from
   {8, 16, 32, 64, 128, 256, 512}, (a) on the 6000 landmarks (the reference
   set NPOR uses), (b) on the fit split with folds grouped by event. Both the
   AUC and the log-loss criterion are recorded; the chosen kNN is then scored
   on the evaluation jets.
2. Calibration: NPOR's score is an estimate of the log-likelihood ratio, so
   sigmoid(score) is a probability. Log-loss, Brier score and expected
   calibration error (10 equal-population bins) are compared with the local
   field, the kNN classifiers and the logistic regression.
3. Fewer labelled reference jets: with n in {300, 1000, 2000, 6000}
   class-stratified jets from the fit split (three draws each), NPOR
   (k = 32, lambda_pi of the model) is compared with kNN tuned by CV on the
   same n jets and with a logistic regression on the same n jets. The
   geometry itself stays the one trained on the full sample; this tests the
   readout stage only. The time of NPOR's spectral stage and of the CV loop
   are recorded.

Development roles only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from npor_journal import wp
from npor_journal.orbital_io import FrozenNPOR, TEST_ROLE
from npor_journal.spectral import spectral_stage, formula_score, summary
from exp05_dimension_optimum import field_spectrum, formula_coefficients
from exp08_sensitivity import stratified_subset

K_GRID = (8, 16, 32, 64, 128, 256, 512)
CLIP = 1e-3


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--fit-role", default="derivative_gate")
    p.add_argument("--eval-role", default="wp_validation")
    p.add_argument("--small-n", type=int, nargs="+", default=[300, 1000, 2000, 6000])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp11_tuned_knn_calibration")
    return p.parse_args(argv)


def knn_proba(X, y, X_query, k):
    knn = KNeighborsClassifier(n_neighbors=int(k), weights="distance").fit(X, y)
    return knn.predict_proba(X_query)[:, int(np.flatnonzero(knn.classes_ == 1)[0])]


def cv_choose_k(X, y, groups=None, seed=0, folds=5):
    """Mean CV AUC and log-loss for every k; returns the table and the choices."""
    if groups is None:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y)
    else:
        splitter = GroupKFold(n_splits=folds).split(X, y, groups)
    splits = list(splitter)
    rows = []
    for k in K_GRID:
        aucs, lls = [], []
        for tr, va in splits:
            if k >= len(tr):
                continue
            p = knn_proba(X[tr], y[tr], X[va], k)
            aucs.append(roc_auc_score(y[va], p))
            lls.append(log_loss(y[va], np.clip(p, CLIP, 1 - CLIP)))
        if aucs:
            rows.append({"k": k, "cv_auc": float(np.mean(aucs)), "cv_log_loss": float(np.mean(lls))})
    table = pd.DataFrame(rows)
    k_auc = int(table.loc[table["cv_auc"].idxmax(), "k"])
    k_ll = int(table.loc[table["cv_log_loss"].idxmin(), "k"])
    return table, k_auc, k_ll


def calibration(y, p, bins=10):
    p = np.clip(p, CLIP, 1 - CLIP)
    order = np.argsort(p)
    ece = 0.0
    for chunk in np.array_split(order, bins):
        ece += len(chunk) / len(p) * abs(p[chunk].mean() - y[chunk].mean())
    return {"log_loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)),
            "ece": float(ece)}


def sigmoid(s):
    return 1.0 / (1.0 + np.exp(-np.asarray(s, float)))


def main(argv=None):
    args = parse_args(argv)
    if TEST_ROLE in (args.fit_role, args.eval_role):
        raise SystemExit("exp11 is a development experiment.")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    rng = np.random.default_rng(args.seed)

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
    X_land = np.asarray(core.base.graph.X, float)
    y_land = np.asarray(core.base.y, int)
    lam = float(core.lambda_pi)

    # ---------------- 1. tuned kNN -----------------------------------------
    t0 = time.time()
    cv_land, k_land_auc, k_land_ll = cv_choose_k(X_land, y_land, seed=args.seed)
    t_cv_land = time.time() - t0
    t0 = time.time()
    cv_fit, k_fit_auc, k_fit_ll = cv_choose_k(U_fit, y_fit, groups=ev_fit, seed=args.seed)
    t_cv_fit = time.time() - t0
    cv_land.assign(reference="landmarks").to_csv(out / "TABLE_cv_landmarks.csv", index=False)
    cv_fit.assign(reference="fit_split").to_csv(out / "TABLE_cv_fit_split.csv", index=False)
    print(f"CV on landmarks: k(AUC)={k_land_auc} k(log-loss)={k_land_ll} ({t_cv_land:.0f}s); "
          f"CV on fit split: k(AUC)={k_fit_auc} k(log-loss)={k_fit_ll} ({t_cv_fit:.0f}s)",
          flush=True)

    # ---------------- scores on the evaluation jets ------------------------
    Phi_ev, _ = extend_frozen_orbitals(model, U_ev, 3)
    spectrum, landmark = field_spectrum(model)
    coef, _ = formula_coefficients(landmark, np.arange(2))
    log_odds = {"npor_formula_K2": Phi_ev[:, :2] @ coef + landmark["mean"]}
    A, _ = query_affinities_sparse(core.base.graph, U_ev)
    post = posterior_from_affinities(A, y_land, core.base.priors,
                                     lambda0=float(getattr(model, "lambda0", 1.0)))
    log_odds["npor_local_field"] = np.log(post[:, 1]) - np.log(post[:, 0])
    proba = {name: sigmoid(s) for name, s in log_odds.items()}
    for k in sorted({32, 128, k_land_auc, k_land_ll}):
        proba[f"knn_landmarks_k{k}"] = knn_proba(X_land, y_land, U_ev, k)
    for k in sorted({k_fit_auc, k_fit_ll}):
        proba[f"knn_fitsplit_k{k}"] = knn_proba(U_fit, y_fit, U_ev, k)
    scaler = StandardScaler().fit(U_fit)
    logit = LogisticRegression(max_iter=5000).fit(scaler.transform(U_fit), y_fit)
    proba["logistic_geometry"] = logit.predict_proba(scaler.transform(U_ev))[:, 1]

    table = wp.table(y_ev, proba)
    cal = pd.DataFrame([{"method": n, **calibration(y_ev, p)} for n, p in proba.items()])
    table = table.merge(cal, on="method")
    table["cv_choice"] = table["method"].map({
        f"knn_landmarks_k{k_land_auc}": "CV-AUC on landmarks",
        f"knn_fitsplit_k{k_fit_auc}": "CV-AUC on fit split"}).fillna("")
    table.to_csv(out / "TABLE_tuned_knn_and_calibration.csv", index=False)
    print(table[["method", "auc", "R70", "log_loss", "brier", "ece", "cv_choice"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

    # ---------------- 3. fewer labelled reference jets ---------------------
    small_rows = []
    for n in args.small_n:
        for rep in range(args.repeats):
            idx = stratified_subset(y_fit, n, rng)
            Xs, ys = U_fit[idx], y_fit[idx]
            t0 = time.time()
            st = spectral_stage(Xs, ys, U_ev, k=32, lam=lam, k_max=64, seed=args.seed + rep)
            npor = summary(st, y_ev)
            t_npor = time.time() - t0
            p_npor = sigmoid(formula_score(st, st["order"][:npor["K_round"]]))
            t0 = time.time()
            _, k_cv, _ = cv_choose_k(Xs, ys, seed=args.seed + rep)
            p_knn = knn_proba(Xs, ys, U_ev, k_cv)
            t_cv = time.time() - t0
            p_k32 = knn_proba(Xs, ys, U_ev, min(32, len(ys) - 1))
            sc = StandardScaler().fit(Xs)
            lr = LogisticRegression(max_iter=5000).fit(sc.transform(Xs), ys)
            p_lr = lr.predict_proba(sc.transform(U_ev))[:, 1]
            row = {"n_labelled": len(ys), "repeat": rep, "r_PF": npor["r_PF"],
                   "npor_auc": npor["auc_formula_round"],
                   "npor_log_loss": calibration(y_ev, p_npor)["log_loss"],
                   "npor_seconds": t_npor,
                   "knn_cv_k": k_cv, "knn_cv_auc": roc_auc_score(y_ev, p_knn),
                   "knn_cv_log_loss": calibration(y_ev, p_knn)["log_loss"],
                   "knn_cv_seconds": t_cv,
                   "knn_k32_auc": roc_auc_score(y_ev, p_k32),
                   "logistic_auc": roc_auc_score(y_ev, p_lr),
                   "logistic_log_loss": calibration(y_ev, p_lr)["log_loss"]}
            small_rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in row.items()}), flush=True)
            pd.DataFrame(small_rows).to_csv(out / "TABLE_fewer_labelled_jets.csv", index=False)

    meta = {"eval_jets": int(len(y_ev)), "lambda_pi": lam,
            "cv_landmarks": {"k_auc": k_land_auc, "k_log_loss": k_land_ll, "seconds": t_cv_land},
            "cv_fit_split": {"k_auc": k_fit_auc, "k_log_loss": k_fit_ll, "seconds": t_cv_fit},
            "seconds": round(time.time() - start, 1)}
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
