#!/usr/bin/env python3
"""
Experiment 10 - is the physical reading of the orbitals specific to NPOR,
and is the second dimension a property of the data or of the potential?

Part A, interpretability controls (development jets, truth read only to
interpret). The truth correlations of exp09 are computed for the NPOR
orbitals AND for control scores that any analysis would have:

    npor_orbital1, npor_orbital2, npor_formula_K2
    logistic_geometry     logistic regression on the full geometry u(x)
    knn_landmarks_k128    distance-weighted kNN on the landmarks
    top3_abs_sd0          mean |d0 significance| of the 3 most displaced
                          tracks (a reconstructed, unlearned observable)
    GN2v01, DL1dv01       the ATLAS scores stored in the release (D_b)

  A1  Spearman correlation with every truth quantity, b and light jets.
  A2  Partial correlations in b jets: correlation of L_xy with the part of
      score X not explained by score Y (rank residuals), e.g. orbital 2
      given the logistic score. A reading is specific to NPOR only if it
      survives this.
  A3  AUC (b vs light) inside quintiles of top3_abs_sd0: how much each score
      separates beyond the leading displacement observable.

Part B, potential controls on jets. The spectral stage is rebuilt on the
model's landmarks with lambda_pi = 0, lambda_pi = 0.1 and lambda_pi = 0.1
with the potential shuffled over the landmarks. r_PF, the top orbitals and
the AUCs are recorded for each.

Development roles only; the locked test is refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from npor_journal.orbital_io import FrozenNPOR, TEST_ROLE, load_cached
from npor_journal.spectral import spectral_stage, summary
from exp05_dimension_optimum import field_spectrum, formula_coefficients
from exp09_orbital_truth import read_rows, truth_frame


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--truth-h5", default=None,
                   help="file with the truth fields (default: --h5-file)")
    p.add_argument("--fit-role", default="derivative_gate")
    p.add_argument("--eval-role", default="wp_validation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp10_interpretability_controls")
    return p.parse_args(argv)


def top3_abs_sd0(h5_file, rows):
    with h5py.File(h5_file, "r") as f:
        trk = read_rows(f["tracks"], rows, ["valid", "lifetimeSignedD0Significance"])
    if "lifetimeSignedD0Significance" not in trk:
        return None
    s = np.where(trk["valid"].astype(bool), np.abs(trk["lifetimeSignedD0Significance"]), 0.0)
    s = -np.sort(-s, axis=1)[:, :3]
    return s.mean(axis=1)


def rank_residual(x, given):
    rx, rg = rankdata(x), rankdata(given)
    slope = np.polyfit(rg, rx, 1)
    return rx - np.polyval(slope, rg)


def main(argv=None):
    args = parse_args(argv)
    if TEST_ROLE in (args.fit_role, args.eval_role):
        raise SystemExit("exp10 is a development experiment; the locked test is not used.")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    truth_h5 = args.truth_h5 or args.h5_file

    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    model = frozen.model
    core = model.core_
    from por_core.working_point_scan import extend_frozen_orbitals

    U_fit, y_fit, ev_fit, _ = frozen.geometry(args.fit_role, args.cache)
    U_ev, y_ev, ev_ev, rows_ev = frozen.geometry(args.eval_role, args.cache)
    if np.intersect1d(ev_fit, ev_ev).size:
        raise RuntimeError("Fit and evaluation roles share events.")
    X_land = np.asarray(core.base.graph.X, float)
    y_land = np.asarray(core.base.y, int)

    # ---------------- scores ------------------------------------------------
    Phi_ev, _ = extend_frozen_orbitals(model, U_ev, 3)
    spectrum, landmark = field_spectrum(model)
    scores = {}
    for k in (0, 1):
        scores[f"npor_orbital{k + 1}"] = Phi_ev[:, k] * np.sign(spectrum["alpha"].iloc[k])
    coef, _ = formula_coefficients(landmark, np.arange(2))
    scores["npor_formula_K2"] = Phi_ev[:, :2] @ coef + landmark["mean"]
    scaler = StandardScaler().fit(U_fit)
    logit = LogisticRegression(max_iter=5000).fit(scaler.transform(U_fit), y_fit)
    scores["logistic_geometry"] = logit.decision_function(scaler.transform(U_ev))
    knn = KNeighborsClassifier(n_neighbors=128, weights="distance").fit(X_land, y_land)
    scores["knn_landmarks_k128"] = knn.predict_proba(U_ev)[:, int(np.flatnonzero(knn.classes_ == 1)[0])]
    sd0 = top3_abs_sd0(args.h5_file, np.asarray(rows_ev, np.int64))
    if sd0 is not None:
        scores["top3_abs_sd0"] = sd0
    cached = Path(args.cache) / f"orbitals_{args.eval_role}.npz"
    if not cached.exists():
        frozen.cache(args.eval_role, args.cache)
    audit = load_cached(cached).audit
    for name, key in (("GN2v01", "GN2v01_paper_Db"), ("DL1dv01", "DL1dv01_paper_Db")):
        if key in audit and np.all(np.isfinite(audit[key])):
            scores[name] = np.asarray(audit[key], float)
    names = list(scores)
    overall = {n: float(roc_auc_score(y_ev, s)) for n, s in scores.items()}
    print("AUC:", json.dumps({k: round(v, 4) for k, v in overall.items()}), flush=True)

    # ---------------- A1: truth correlations for every score ---------------
    truth, raw_counts = truth_frame(truth_h5, np.asarray(rows_ev, np.int64), y_ev)
    quantities = [c for c in truth.columns if c != "y"]
    for label, mask in (("b_jets", y_ev == 1), ("light_jets", y_ev == 0)):
        rows = []
        for q in quantities:
            v = truth[q].to_numpy(float)[mask]
            ok = np.isfinite(v)
            if ok.sum() < 20 or np.nanstd(v[ok]) == 0:
                continue
            row = {"quantity": q, "n": int(ok.sum())}
            for n in names:
                row[n] = spearmanr(scores[n][mask][ok], v[ok]).correlation
            rows.append(row)
        pd.DataFrame(rows).to_csv(out / f"TABLE_A1_truth_correlations_{label}.csv", index=False)

    # ---------------- A2: partial correlations in b jets --------------------
    bmask = y_ev == 1
    partial_rows = []
    pairs = [("npor_orbital2", "logistic_geometry"), ("logistic_geometry", "npor_orbital2"),
             ("npor_orbital1", "logistic_geometry"), ("npor_orbital1", "npor_orbital2"),
             ("npor_orbital2", "top3_abs_sd0"), ("logistic_geometry", "top3_abs_sd0"),
             ("GN2v01", "top3_abs_sd0"), ("npor_orbital2", "GN2v01")]
    for q in ("b_hadron_Lxy_mm", "n_heavy_flavour", "jet_pt_GeV", "n_tracks"):
        if q not in truth:
            continue
        v = truth[q].to_numpy(float)[bmask]
        ok = np.isfinite(v)
        if ok.sum() < 20:
            continue
        for x, g in pairs:
            if x not in scores or g not in scores:
                continue
            res = rank_residual(scores[x][bmask][ok], scores[g][bmask][ok])
            partial_rows.append({"quantity": q, "score": x, "given": g,
                                 "rho_plain": spearmanr(scores[x][bmask][ok], v[ok]).correlation,
                                 "rho_partial": spearmanr(res, v[ok]).correlation,
                                 "rho_score_given": spearmanr(scores[x][bmask][ok],
                                                             scores[g][bmask][ok]).correlation})
    pd.DataFrame(partial_rows).to_csv(out / "TABLE_A2_partial_correlations_b_jets.csv", index=False)

    # ---------------- A3: AUC inside displacement quintiles ----------------
    bin_rows = []
    if "top3_abs_sd0" in scores:
        edges = np.quantile(scores["top3_abs_sd0"], [0.2, 0.4, 0.6, 0.8])
        bins = np.digitize(scores["top3_abs_sd0"], edges)
        for b in range(5):
            sel = bins == b
            if len(np.unique(y_ev[sel])) < 2:
                continue
            row = {"quintile": b + 1, "n": int(sel.sum()), "b_fraction": float(y_ev[sel].mean()),
                   "sd0_low": float(scores["top3_abs_sd0"][sel].min()),
                   "sd0_high": float(scores["top3_abs_sd0"][sel].max())}
            for n in names:
                if n != "top3_abs_sd0":
                    row[n] = float(roc_auc_score(y_ev[sel], scores[n][sel]))
            bin_rows.append(row)
    pd.DataFrame(bin_rows).to_csv(out / "TABLE_A3_auc_in_sd0_quintiles.csv", index=False)

    # ---------------- B: potential controls on jets ------------------------
    lam_model = float(core.lambda_pi)
    control_rows = []
    for name, lam, shuffle in (("lambda0", 0.0, False),
                               ("lambda_model", lam_model, False),
                               ("lambda_model_shuffledV", lam_model, True)):
        st = spectral_stage(X_land, y_land, U_ev, k=32, lam=lam, k_max=64,
                            seed=args.seed, shuffle_potential=shuffle)
        row = {"operator": name, "lambda_pi": lam, **summary(st, y_ev)}
        control_rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in row.items()}), flush=True)
    pd.DataFrame(control_rows).to_csv(out / "TABLE_B_potential_controls.csv", index=False)

    meta = {"eval_jets": int(len(y_ev)), "auc": overall, "scores": names,
            "lambda_model": lam_model, "raw_origin_label_counts": raw_counts,
            "seconds": round(time.time() - start, 1)}
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
