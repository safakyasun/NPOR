#!/usr/bin/env python3
"""
Experiment 16 - development results at the main setting, lambda_pi = 0.

The paper's main setting is lambda_pi = 0 (declared for the locked test).
Earlier development runs used the model's lambda_pi = 0.1 for the k and
landmark scans, the working-point and calibration numbers and the truth
correlations. This script repeats them at lambda_pi = 0, on the same roles
and with the same random subsets as exp08, and records how close the
lambda = 0 decision orbital is to the orbitals analysed before.

  1. k scan {16, 32, 64, 128} and landmark scan {2000, 6000, 12000, all}
     at lambda_pi = 0 (exp08.run_config; same rng seed and order as exp08).
  2. Full metrics on the evaluation role for lambda_pi = 0 and the model
     lambda: AUC, light rejection at 60/70/77/85%, log-loss, Brier, ECE,
     r_PF, leading orbitals and the cost of the round(r_PF) truncation.
  3. What the lambda = 0 decision orbital follows: Spearman correlations
     with simulation truth in b and light jets, its correlation with the
     model's own orbitals and with the logistic score, and the AUC in
     quintiles of the top-3 |d0| significance.

Development roles only.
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
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from npor_journal import wp
from npor_journal.orbital_io import FrozenNPOR, TEST_ROLE
from npor_journal.spectral import spectral_stage
from exp08_sensitivity import run_config, stratified_subset
from exp09_orbital_truth import truth_frame
from exp10_interpretability_controls import top3_abs_sd0
from exp11_tuned_knn_calibration import calibration, sigmoid
from exp15_locked_test import npor_block


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--truth-h5", default=None)
    p.add_argument("--fit-role", default="derivative_gate")
    p.add_argument("--eval-role", default="wp_validation")
    p.add_argument("--k-values", type=int, nargs="+", default=[16, 32, 64, 128])
    p.add_argument("--landmark-values", type=int, nargs="+", default=[2000, 6000, 12000, -1])
    p.add_argument("--k-max", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp16_lambda0_dev")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if TEST_ROLE in (args.fit_role, args.eval_role):
        raise SystemExit("exp16 is a development experiment.")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    truth_h5 = args.truth_h5 or args.h5_file
    rng = np.random.default_rng(args.seed)

    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    model, core = frozen.model, frozen.model.core_
    from por_core.working_point_scan import extend_frozen_orbitals
    X_model = np.asarray(core.base.graph.X, float)
    y_model = np.asarray(core.base.y, int)
    U_fit, y_fit, ev_fit, _ = frozen.geometry(args.fit_role, args.cache)
    U_ev, y_ev, ev_ev, rows_ev = frozen.geometry(args.eval_role, args.cache)
    y_ev = np.asarray(y_ev, int)
    if np.intersect1d(ev_fit, ev_ev).size:
        raise RuntimeError("Fit and evaluation roles share events.")

    # ---- 1. scans at lambda = 0 (same subsets as exp08) -----------------
    rows = []

    def record(scan, value, X, y, k):
        r = run_config(X, y, U_ev, y_ev, k, 0.0, args.k_max, args.seed)
        r.update({"scan": scan, "value": value, "landmarks": len(y), "k": k, "lambda_pi": 0.0})
        rows.append(r)
        print(json.dumps({key: (round(v, 4) if isinstance(v, float) else v)
                          for key, v in r.items()}), flush=True)

    for k in args.k_values:
        record("k", k, X_model, y_model, k)
    for n in args.landmark_values:
        idx = stratified_subset(y_fit, n, rng)
        record("landmarks", len(idx), U_fit[idx], y_fit[idx], 32)
    scans = pd.DataFrame(rows)
    scans.to_csv(out / "TABLE_scans_lambda0.csv", index=False)
    spread = []
    for scan, sub in scans.groupby("scan"):
        entry = {"scan": scan}
        for col in ("auc_npor_field_top", "auc_npor_all64", "auc_local_field",
                    "auc_knn_same", "r_PF"):
            entry[col + "_spread"] = float(sub[col].max() - sub[col].min())
        spread.append(entry)
    pd.DataFrame(spread).to_csv(out / "TABLE_spread_lambda0.csv", index=False)

    # ---- 2. full metrics, main and secondary setting --------------------
    lam_model = float(core.lambda_pi)
    scores, npor_rows, stages = {}, [], {}
    for label, lam in (("main", 0.0), ("secondary", lam_model)):
        st = spectral_stage(X_model, y_model, U_ev, k=32, lam=lam, k_max=args.k_max,
                            seed=args.seed)
        stages[label] = st
        s, rep = npor_block(st, y_ev, label)
        rep["lambda_pi"] = lam
        scores.update(s)
        npor_rows.append(rep)
    # field spectrum and AUC against the number of retained orbitals
    from npor_journal.spectral import formula_score
    k_rows = []
    for label, st in stages.items():
        usable = st["usable"]
        pd.DataFrame({"orbital": np.arange(1, len(st["power"]) + 1),
                      "eigenvalue": st["eigenvalues"], "alpha": st["alpha"],
                      "power": st["power"],
                      "q": st["power"] / st["power"][:usable].sum(),
                      "kappa": st["power"] / st["total"],
                      "rank_by_power": np.argsort(np.argsort(-st["power"])) + 1}
                     ).to_csv(out / f"TABLE_field_spectrum_{label}.csv", index=False)
        for K in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64):
            if K <= usable:
                k_rows.append({"setting": label, "K": K,
                               "auc": roc_auc_score(y_ev, formula_score(st, st["order"][:K])),
                               "kappa": float(st["power"][st["order"][:K]].sum() / st["total"])})
    pd.DataFrame(k_rows).to_csv(out / "TABLE_auc_vs_K.csv", index=False)

    scaler = StandardScaler().fit(U_fit)
    logit = LogisticRegression(max_iter=5000).fit(scaler.transform(U_fit), y_fit)
    scores["logistic_geometry"] = logit.decision_function(scaler.transform(U_ev))
    perf = wp.table(y_ev, scores)
    cal = pd.DataFrame([{"method": n, **calibration(y_ev, sigmoid(s))}
                        for n, s in scores.items() if not n.endswith("_orbital")])
    perf = perf.merge(cal, on="method", how="left")
    perf.to_csv(out / "TABLE_metrics_lambda0.csv", index=False)
    pd.DataFrame(npor_rows).to_csv(out / "TABLE_npor_lambda0.csv", index=False)
    print(pd.DataFrame(npor_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(perf[["method", "auc", "R70", "R77", "log_loss", "ece"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

    # ---- 3. what the lambda = 0 decision orbital follows -----------------
    Phi_frozen, _ = extend_frozen_orbitals(model, U_ev, 3)
    interp = {"npor_main_orbital": scores["npor_main_orbital"],
              "npor_main_formula": scores["npor_main_formula"],
              "npor_secondary_orbital": scores["npor_secondary_orbital"],
              "logistic_geometry": scores["logistic_geometry"]}
    for j in range(Phi_frozen.shape[1]):
        interp[f"model_orbital{j + 1}"] = Phi_frozen[:, j]
    sd0 = top3_abs_sd0(args.h5_file, np.asarray(rows_ev, np.int64))
    if sd0 is not None:
        interp["top3_abs_sd0"] = sd0
    agree = []
    for jets, mask in (("all", np.ones(len(y_ev), bool)), ("b_jets", y_ev == 1),
                       ("light_jets", y_ev == 0)):
        for other in [n for n in interp if n != "npor_main_orbital"]:
            agree.append({"jets": jets, "with": other,
                          "abs_spearman": abs(spearmanr(interp["npor_main_orbital"][mask],
                                                        np.asarray(interp[other])[mask]).correlation)})
    pd.DataFrame(agree).to_csv(out / "TABLE_main_orbital_agreement.csv", index=False)

    truth, _ = truth_frame(truth_h5, np.asarray(rows_ev, np.int64), y_ev)
    for jets, mask in (("b_jets", y_ev == 1), ("light_jets", y_ev == 0)):
        trows = []
        for q in (c for c in truth.columns if c != "y"):
            v = truth[q].to_numpy(float)[mask]
            ok = np.isfinite(v)
            if ok.sum() < 20 or np.nanstd(v[ok]) == 0:
                continue
            row = {"quantity": q, "n": int(ok.sum())}
            for n, s in interp.items():
                row[n] = spearmanr(np.asarray(s)[mask][ok], v[ok]).correlation
            trows.append(row)
        pd.DataFrame(trows).to_csv(out / f"TABLE_truth_lambda0_{jets}.csv", index=False)

    if sd0 is not None:
        edges = np.quantile(sd0, np.linspace(0, 1, 6))
        qrows = []
        for qi in range(5):
            m = (sd0 >= edges[qi]) & ((sd0 < edges[qi + 1]) if qi < 4 else (sd0 <= edges[qi + 1]))
            if len(np.unique(y_ev[m])) < 2:
                continue
            qrows.append({"quintile": qi + 1, "n": int(m.sum()), "b_fraction": float(y_ev[m].mean()),
                          **{n: roc_auc_score(y_ev[m], scores[n][m])
                             for n in ("npor_main_formula", "npor_secondary_formula",
                                       "logistic_geometry")}})
        pd.DataFrame(qrows).to_csv(out / "TABLE_sd0_quintiles_lambda0.csv", index=False)

    meta = {"eval_jets": int(len(y_ev)), "lambda_model": lam_model,
            "seconds": round(time.time() - start, 1)}
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
