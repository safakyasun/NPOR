#!/usr/bin/env python3
"""
Experiment 12 - NPOR on a geometry that was not trained as a b-vs-light
classifier.

The learned geometry u(x) is shaped by auxiliary logistic heads, so "one
coordinate is enough" and "it follows displacement" could be inherited from
that training. Here the spectral stage runs instead on 13 reconstructed,
unlearned quantities per jet:

    the signed d0 significance of the 4 tracks with the largest |s_d0|,
    the z0 significance of the same 4 tracks,
    the number of tracks with s_d0 > 2.5 and with s_d0 > 5,
    the number of valid tracks, log(1 + pT/GeV), |eta|.

Significances go through sign(x) log(1+|x|); all features are standardised
on the fit split. Nothing is trained except the readouts.

Recorded on the evaluation jets: r_PF and the AUCs for lambda_pi in
{0, 0.1, 0.25}; the k scan {16, 32, 64, 128} for NPOR and kNN; a logistic
regression and a CV-tuned kNN on the same features; and the truth and score
correlations of the leading orbital. Landmarks are 6000 class-stratified
jets of the base split, as in the main model. Development roles only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from npor_journal import wp
from npor_journal.orbital_io import FrozenNPOR, TEST_ROLE
from npor_journal.spectral import oriented_orbital, spectral_stage, summary, formula_score
from exp08_sensitivity import stratified_subset
from exp09_orbital_truth import read_rows, truth_frame
from exp11_tuned_knn_calibration import cv_choose_k, knn_proba

FEATURES = ([f"sd0_{i}" for i in range(1, 5)] + [f"sz0_{i}" for i in range(1, 5)]
            + ["n_sd0_gt2p5", "n_sd0_gt5", "n_tracks", "log_pt", "abs_eta"])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--truth-h5", default=None)
    p.add_argument("--landmark-role", default="base")
    p.add_argument("--landmarks", type=int, default=6000)
    p.add_argument("--fit-role", default="derivative_gate")
    p.add_argument("--eval-role", default="wp_validation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="outputs/exp12_highlevel_geometry")
    return p.parse_args(argv)


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def features(h5_file, rows):
    rows = np.asarray(rows, np.int64)
    with h5py.File(h5_file, "r") as f:
        names = f["jets"].dtype.names
        pt_name = "pt_btagJes" if "pt_btagJes" in names else "pt"
        eta_name = "eta_btagJes" if "eta_btagJes" in names else "eta"
        jets = read_rows(f["jets"], rows, [pt_name, eta_name])
        trk = read_rows(f["tracks"], rows, ["valid", "lifetimeSignedD0Significance",
                                            "lifetimeSignedZ0SinThetaSignificance"])
    valid = trk["valid"].astype(bool)
    sd0 = np.where(valid, trk["lifetimeSignedD0Significance"], 0.0)
    sz0 = np.where(valid, trk["lifetimeSignedZ0SinThetaSignificance"], 0.0)
    order = np.argsort(-np.abs(sd0), axis=1)[:, :4]
    take = lambda a: np.take_along_axis(a, order, axis=1)
    X = np.column_stack([
        slog(take(sd0)), slog(take(sz0)),
        (sd0 > 2.5).sum(axis=1), (sd0 > 5.0).sum(axis=1), valid.sum(axis=1),
        np.log1p(np.asarray(jets[pt_name], float) / 1000.0),
        np.abs(np.asarray(jets[eta_name], float)),
    ]).astype(float)
    return X


def main(argv=None):
    args = parse_args(argv)
    if TEST_ROLE in (args.landmark_role, args.fit_role, args.eval_role):
        raise SystemExit("exp12 is a development experiment.")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    rng = np.random.default_rng(args.seed)

    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    ds = frozen.dataset

    def role(name, n=None):
        idx = np.asarray(frozen.splits[name], int)
        if n is not None:
            idx = idx[stratified_subset(ds.y[idx], n, rng)]
        return idx

    idx_land = role(args.landmark_role, args.landmarks)
    idx_fit = role(args.fit_role)
    idx_ev = role(args.eval_role)
    for a, b in ((idx_land, idx_ev), (idx_fit, idx_ev)):
        if np.intersect1d(ds.group_id[a], ds.group_id[b]).size:
            raise RuntimeError("Reference and evaluation jets share events.")
    X_land_raw = features(args.h5_file, ds.row_index[idx_land])
    X_fit_raw = features(args.h5_file, ds.row_index[idx_fit])
    X_ev_raw = features(args.h5_file, ds.row_index[idx_ev])
    mu, sd = X_fit_raw.mean(axis=0), X_fit_raw.std(axis=0)
    sd[sd == 0] = 1.0
    X_land, X_fit, X_ev = ((X - mu) / sd for X in (X_land_raw, X_fit_raw, X_ev_raw))
    y_land, y_fit, y_ev = ds.y[idx_land], ds.y[idx_fit], ds.y[idx_ev]
    print(f"features {X_ev.shape[1]}: landmarks {len(y_land)}, fit {len(y_fit)}, "
          f"eval {len(y_ev)}", flush=True)

    rows, stages = [], {}
    for lam in (0.0, 0.1, 0.25):
        st = spectral_stage(X_land, y_land, X_ev, k=32, lam=lam, k_max=64, seed=args.seed)
        stages[lam] = st
        rows.append({"scan": "lambda_pi", "value": lam, "k": 32, "lambda_pi": lam,
                     **summary(st, y_ev), "auc_knn_same": None})
    for k in (16, 32, 64, 128):
        st = spectral_stage(X_land, y_land, X_ev, k=k, lam=0.1, k_max=64, seed=args.seed)
        rows.append({"scan": "k", "value": k, "k": k, "lambda_pi": 0.1, **summary(st, y_ev),
                     "auc_knn_same": roc_auc_score(y_ev, knn_proba(X_land, y_land, X_ev, k))})
    scan = pd.DataFrame(rows)
    scan.to_csv(out / "TABLE_npor_scans.csv", index=False)
    print(scan.drop(columns=["seconds"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"),
          flush=True)

    # baselines on the same features
    logit = LogisticRegression(max_iter=5000).fit(X_fit, y_fit)
    s_logit = logit.decision_function(X_ev)
    _, k_cv, _ = cv_choose_k(X_land, y_land, seed=args.seed)
    st = stages[0.1]
    scores = {
        "npor_formula_round_lambda0.1": formula_score(st, st["order"][:max(1, int(round(st["r_PF"])))]),
        "npor_formula_round_lambda0": formula_score(
            stages[0.0], stages[0.0]["order"][:max(1, int(round(stages[0.0]["r_PF"])))]),
        "npor_top_orbital_lambda0.1": oriented_orbital(st, st["order"][0]),
        "local_field": st["local_field_eval"],
        "knn_landmarks_k32": knn_proba(X_land, y_land, X_ev, 32),
        f"knn_landmarks_cv_k{k_cv}": knn_proba(X_land, y_land, X_ev, k_cv),
        "logistic_features": s_logit,
    }
    table = wp.table(y_ev, scores)
    table.to_csv(out / "TABLE_highlevel_baselines.csv", index=False)
    print(table[["method", "auc", "R70", "R77"]].to_string(index=False,
                                                         float_format=lambda v: f"{v:.4f}"))

    # what the leading orbitals follow
    truth, _ = truth_frame(args.truth_h5 or args.h5_file, ds.row_index[idx_ev], y_ev)
    corr = []
    top2 = [oriented_orbital(st, c) for c in st["order"][:2]]
    for label, mask in (("all", np.ones(len(y_ev), bool)), ("b_jets", y_ev == 1),
                        ("light_jets", y_ev == 0)):
        for j, orb in enumerate(top2):
            entry = {"jets": label, "orbital_rank_by_power": j + 1,
                     "orbital_index": int(st["order"][j]) + 1,
                     "rho_logistic": spearmanr(orb[mask], s_logit[mask]).correlation,
                     "rho_sd0_1": spearmanr(orb[mask], X_ev_raw[mask, 0]).correlation}
            for q in ("b_hadron_Lxy_mm", "jet_pt_GeV", "n_tracks", "n_heavy_flavour"):
                if q in truth:
                    v = truth[q].to_numpy(float)[mask]
                    ok = np.isfinite(v)
                    entry[f"rho_{q}"] = (spearmanr(orb[mask][ok], v[ok]).correlation
                                         if ok.sum() >= 20 else np.nan)
            corr.append(entry)
    pd.DataFrame(corr).to_csv(out / "TABLE_orbital_correlations.csv", index=False)

    k_rows = scan[scan.scan == "k"]
    spread = {"npor_auc_spread_over_k": float(np.ptp(k_rows["auc_formula_round"].to_numpy(float))),
              "knn_auc_spread_over_k": float(np.ptp(k_rows["auc_knn_same"].to_numpy(float))),
              "r_PF_lambda0": float(stages[0.0]["r_PF"]), "r_PF_lambda0.1": float(st["r_PF"]),
              "knn_cv_k": int(k_cv), "features": FEATURES,
              "seconds": round(time.time() - start, 1)}
    (out / "summary.json").write_text(json.dumps(spread, indent=2), encoding="utf-8")
    print(json.dumps(spread, indent=2))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
