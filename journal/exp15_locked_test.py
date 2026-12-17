#!/usr/bin/env python3
"""
Experiment 15 - the locked test, b against light jets. Opened once.

Every setting comes from LOCKED_TEST_DECLARATION.json, which is fixed before
the run. The order is:

  1. refuse to run if this output already holds a scored test;
  2. record the declaration, its SHA-256 and the SHA-256 of this script,
     before any test jet is read;
  3. everything that needs data is fitted on development roles only:
     the kNN k by cross-validation on the landmarks, the logistic regression
     on the fit role; NPOR uses the model's own landmarks;
  4. the test role is encoded and every declared method is scored once;
  5. the status file is written; a second run on the same output stops.

Outputs:
  TABLE_locked_performance.csv   AUC, light rejection, calibration
  TABLE_locked_npor.csv          r_PF, leading orbitals, truncation cost,
                                 for the main (lambda = 0) and the secondary
                                 (model lambda) setting
  TABLE_locked_bootstrap.csv     paired AUC differences, resampled by event
  TABLE_locked_truth_{b,light}_jets.csv   what each score follows
  locked_test_per_jet.csv.gz     per-jet scores and leading orbitals
  locked_test_summary.json       counts, choices, timing, hardware
  LOCKED_TEST_STATUS.json        the lock
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from npor_journal import wp
from npor_journal.orbital_io import FrozenNPOR, TEST_ROLE
from npor_journal.spectral import formula_score, oriented_orbital, spectral_stage
from exp09_orbital_truth import truth_frame
from exp10_interpretability_controls import top3_abs_sd0
from exp11_tuned_knn_calibration import calibration, cv_choose_k, knn_proba, sigmoid

HERE = Path(__file__).resolve().parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--truth-h5", default=None)
    p.add_argument("--declaration", default=str(HERE / "LOCKED_TEST_DECLARATION.json"))
    p.add_argument("--cache", default="outputs/cache",
                   help="cache of DEVELOPMENT roles only (the test geometry is kept in --output)")
    p.add_argument("--output", default="outputs/exp15_locked_test")
    return p.parse_args(argv)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def npor_block(stage, y, label):
    """Scores, the dimension report and the truncation cost of one setting."""
    k_round = max(1, int(round(stage["r_PF"])))
    order = stage["order"]
    top = order[:k_round]
    usable = np.arange(stage["usable"])
    power = stage["power"][:stage["usable"]]
    scores = {
        f"npor_{label}_orbital": oriented_orbital(stage, order[0]),
        f"npor_{label}_formula": formula_score(stage, top),
        f"npor_{label}_all_orbitals": formula_score(stage, usable),
    }
    report = {
        "setting": label,
        "r_PF": stage["r_PF"],
        "K_round": k_round,
        "leading_orbitals": " ".join(str(int(c) + 1) for c in top),
        "share_of_projected_power_kept": float(power[top].sum() / power.sum()),
        "share_of_field_variance_kept": float(stage["power"][top].sum() / stage["total"]),
        "share_of_field_variance_all_orbitals": float(power.sum() / stage["total"]),
        "usable_orbitals": int(stage["usable"]),
        "auc_orbital": roc_auc_score(y, scores[f"npor_{label}_orbital"]),
        "auc_formula": roc_auc_score(y, scores[f"npor_{label}_formula"]),
        "auc_all_orbitals": roc_auc_score(y, scores[f"npor_{label}_all_orbitals"]),
        "truncation_cost_auc": (roc_auc_score(y, scores[f"npor_{label}_all_orbitals"])
                                - roc_auc_score(y, scores[f"npor_{label}_formula"])),
        "spectral_stage_seconds": stage["seconds"],
    }
    return scores, report


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "LOCKED_TEST_STATUS.json"
    if status_path.exists() and json.loads(status_path.read_text()).get("scored"):
        raise SystemExit(f"The locked test in {out} has already been scored. Nothing was run.")
    started = time.time()
    truth_h5 = args.truth_h5 or args.h5_file
    decl = json.loads(Path(args.declaration).read_text(encoding="utf-8"))
    npor_cfg, base_cfg = decl["npor"], decl["baselines"]

    # ---- 1. load the frozen model; check the roles do not share events ----
    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    model, core, ds = frozen.model, frozen.model.core_, frozen.dataset
    roles = {r: np.asarray(i, int) for r, i in frozen.splits.items()
             if r not in ("sampled_source_rows", "sampled_event_numbers")
             and np.asarray(i).ndim == 1}
    test_idx = roles[TEST_ROLE]
    test_events = np.unique(ds.group_id[test_idx])
    shared = {r: int(np.intersect1d(np.unique(ds.group_id[i]), test_events).size)
              for r, i in roles.items() if r != TEST_ROLE}
    if any(shared.values()):
        raise RuntimeError(f"development roles share events with the test role: {shared}")
    repo_lock = Path(args.model_dir) / "test_scoring_status.json"

    # ---- 2. record the declaration before any test jet is read ------------
    lam_secondary = (float(core.lambda_pi) if npor_cfg["secondary_lambda_pi"] == "model"
                     else float(npor_cfg["secondary_lambda_pi"]))
    record = {
        "declaration_file": str(Path(args.declaration).resolve()),
        "declaration_sha256": sha256(args.declaration),
        "script_sha256": sha256(__file__),
        "model_dir": str(Path(args.model_dir).resolve()),
        "recorded_before_test_was_read": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "main_lambda_pi": float(npor_cfg["main_lambda_pi"]),
        "secondary_lambda_pi": lam_secondary,
        # the training run writes this file with "scored": false; only a
        # true value means the repository's own test scorer has been run
        "repository_scorer_already_run_on_this_model": bool(
            repo_lock.exists() and json.loads(repo_lock.read_text()).get("scored")),
        "events_shared_with_test_role": shared,
        "declaration": decl,
    }
    (out / "DECLARATION_AS_USED.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("declaration recorded:", record["declaration_sha256"][:16], flush=True)

    # ---- 3. development fits ----------------------------------------------
    X_land = np.asarray(core.base.graph.X, float)
    y_land = np.asarray(core.base.y, int)
    cv = base_cfg["knn_cv"]
    t0 = time.time()
    cv_table, k_cv_auc, k_cv_ll = cv_choose_k(X_land, y_land, seed=int(cv["seed"]),
                                              folds=int(cv["folds"]))
    t_cv = time.time() - t0
    k_cv = k_cv_auc if cv["criterion"].upper() == "AUC" else k_cv_ll
    cv_table.to_csv(out / "TABLE_dev_knn_cv.csv", index=False)
    lg = base_cfg["logistic"]
    U_fit, y_fit, ev_fit, _ = frozen.geometry(lg["fit_role"], args.cache)
    if np.intersect1d(ev_fit, test_events).size:
        raise RuntimeError("logistic fit role shares events with the test role")
    scaler = StandardScaler().fit(U_fit)
    logit = LogisticRegression(max_iter=int(lg["max_iter"])).fit(scaler.transform(U_fit), y_fit)
    print(f"development fits done: kNN-CV k = {k_cv} ({t_cv:.1f} s), "
          f"logistic on {lg['fit_role']} ({len(y_fit)} jets)", flush=True)

    # ---- 4. open the test --------------------------------------------------
    t0 = time.time()
    U_te, y_te, ev_te, rows_te = frozen.geometry(TEST_ROLE, out / "test_cache")
    t_encode = time.time() - t0
    y_te = np.asarray(y_te, int)
    print(f"test encoded: {len(y_te)} jets ({int(y_te.sum())} b) in {t_encode:.0f} s", flush=True)

    scores, npor_rows, stages = {}, [], {}
    for label, lam in (("main", float(npor_cfg["main_lambda_pi"])), ("secondary", lam_secondary)):
        st = spectral_stage(X_land, y_land, U_te, k=int(npor_cfg["graph_k"]), lam=lam,
                            k_max=int(npor_cfg["k_max"]), seed=int(npor_cfg["graph_seed"]))
        stages[label] = st
        s, rep = npor_block(st, y_te, label)
        rep["lambda_pi"] = lam
        scores.update(s)
        npor_rows.append(rep)
    scores["npor_local_field"] = stages["main"]["local_field_eval"]
    for k in base_cfg["knn_fixed_k_on_landmarks"]:
        scores[f"knn_landmarks_k{k}"] = knn_proba(X_land, y_land, U_te, k)
    scores["knn_cv"] = knn_proba(X_land, y_land, U_te, k_cv)
    scores["logistic_geometry"] = logit.decision_function(scaler.transform(U_te))
    audit = {k: np.asarray(v)[test_idx] for k, v in ds.audit_scores.items()}
    for name in base_cfg["atlas_reference"]:
        if name in audit and np.all(np.isfinite(audit[name])):
            scores[name.replace("_paper_Db", "")] = np.asarray(audit[name], float)

    # performance: AUC, rejection, calibration (scores that are log-odds -> sigmoid)
    perf = wp.table(y_te, scores)
    as_prob = {}
    for name, s in scores.items():
        if name.startswith("knn"):
            as_prob[name] = s
        elif name.startswith("npor") and not name.endswith("_orbital"):
            as_prob[name] = sigmoid(s)
        elif name == "logistic_geometry":
            as_prob[name] = sigmoid(s)
    cal = pd.DataFrame([{"method": n, **calibration(y_te, p)} for n, p in as_prob.items()])
    perf = perf.merge(cal, on="method", how="left")
    perf.to_csv(out / "TABLE_locked_performance.csv", index=False)
    npor_table = pd.DataFrame(npor_rows)
    npor_table.to_csv(out / "TABLE_locked_npor.csv", index=False)
    print(npor_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    print(perf[["method", "auc", "R70", "R77", "log_loss", "ece"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

    # paired bootstrap over events
    bs = decl["metrics"]["paired_bootstrap"]
    boot_rows = []
    for a, b in bs["pairs"]:
        if a in scores and b in scores:
            res = wp.paired_bootstrap(y_te, scores[a], scores[b], event_number=ev_te,
                                      n=int(bs["replicates"]), seed=int(bs["seed"]))
            boot_rows.append({"a": a, "b": b, **{k: (json.dumps(v) if isinstance(v, list) else v)
                                                 for k, v in res.items()}})
    pd.DataFrame(boot_rows).to_csv(out / "TABLE_locked_bootstrap.csv", index=False)

    # what each score follows (simulation truth, read only to interpret)
    sd0 = top3_abs_sd0(args.h5_file, np.asarray(rows_te, np.int64))
    interp = {n: scores[n] for n in ("npor_main_orbital", "npor_main_formula",
                                    "logistic_geometry", "knn_cv", "GN2v01", "DL1dv01")
              if n in scores}
    if sd0 is not None:
        interp["top3_abs_sd0"] = sd0
    truth, _ = truth_frame(truth_h5, np.asarray(rows_te, np.int64), y_te)
    for jets, mask in (("b_jets", y_te == 1), ("light_jets", y_te == 0)):
        rows = []
        for q in (c for c in truth.columns if c != "y"):
            v = truth[q].to_numpy(float)[mask]
            ok = np.isfinite(v)
            if ok.sum() < 20 or np.nanstd(v[ok]) == 0:
                continue
            row = {"quantity": q, "n": int(ok.sum())}
            for n, s in interp.items():
                row[n] = spearmanr(np.asarray(s)[mask][ok], v[ok]).correlation
            rows.append(row)
        pd.DataFrame(rows).to_csv(out / f"TABLE_locked_truth_{jets}.csv", index=False)

    # per-jet file for the distribution figure
    main = stages["main"]
    per_jet = pd.DataFrame({"source_row": np.asarray(rows_te, np.int64),
                            "event_number": np.asarray(ev_te, np.int64),
                            "y_b1_light0": y_te})
    for j, c in enumerate(main["order"][:3]):
        per_jet[f"main_orbital_rank{j + 1}_index{int(c) + 1}"] = oriented_orbital(main, c)
    for n, s in scores.items():
        per_jet[n] = np.asarray(s, float)
    per_jet.to_csv(out / "locked_test_per_jet.csv.gz", index=False, float_format="%.6g")

    summary = {
        "test_jets": int(len(y_te)), "test_b": int(y_te.sum()), "test_light": int((y_te == 0).sum()),
        "test_events": int(len(np.unique(ev_te))),
        "knn_cv_k": int(k_cv), "knn_cv_k_by_log_loss": int(k_cv_ll),
        "lambda_pi": {"main": float(npor_cfg["main_lambda_pi"]), "secondary": lam_secondary},
        "logistic_fit_jets": int(len(y_fit)),
        "seconds": {"test_encoding": round(t_encode, 1),
                    "test_encoding_per_1000_jets": round(1000 * t_encode / max(1, len(y_te)), 2),
                    "spectral_stage_main": round(stages["main"]["seconds"], 2),
                    "spectral_stage_secondary": round(stages["secondary"]["seconds"], 2),
                    "knn_cv_on_landmarks": round(t_cv, 2),
                    "total": round(time.time() - started, 1)},
        "hardware": {"cpu_model": cpu_model(), "logical_cpus_visible": os.cpu_count(),
                     "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                     "host": platform.node(), "python": platform.python_version(),
                     "numpy": np.__version__},
    }
    (out / "locked_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    status_path.write_text(json.dumps({
        "scored": True, "when": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "declaration_sha256": record["declaration_sha256"],
        "script_sha256": record["script_sha256"]}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"locked test scored once; written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
