"""Collect the protocol-corrected (v2) results of all seeds.

Usage: python aggregate_v2.py RESULTS_DIR OUTPUT_DIR
RESULTS_DIR holds journal_results_v2/seed_N and runs_v2/seed_N.
Writes TABLE_v2_per_seed.csv and v2_summary.json (mean, sd, min, max).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = sorted(int(p.name.split("_")[1]) for p in (ROOT / "journal_results_v2").glob("seed_*"))
NAMES = {"8453": "global two-head", "8910": "balanced two-head", "12967": "wide local"}


def tab(path, key):
    return pd.read_csv(path).set_index(key)


records = []
for s in SEEDS:
    run, res = ROOT / "runs_v2" / f"seed_{s}", ROOT / "journal_results_v2" / f"seed_{s}"
    enc = json.load(open(run / "selected_self_configuring_encoder.json"))
    sel = json.load(open(run / "selected_derivative_gated_dimension.json"))
    fin = pd.read_csv(run / "development_por_finalists.csv")
    base = tab(res / "exp06_baselines_correlation" / "TABLE_baselines.csv", "method")
    ctrl = tab(res / "exp03_controls" / "TABLE_equal_dimension_controls.csv", "method")
    spread = tab(res / "exp08_sensitivity" / "TABLE_spread.csv", "scan")
    pot = tab(res / "exp10_interpretability_controls" / "TABLE_B_potential_controls.csv", "operator")
    part = pd.read_csv(res / "exp10_interpretability_controls" / "TABLE_A2_partial_correlations_b_jets.csv")
    a1b = tab(res / "exp10_interpretability_controls" / "TABLE_A1_truth_correlations_b_jets.csv", "quantity")
    quint = pd.read_csv(res / "exp10_interpretability_controls" / "TABLE_A3_auc_in_sd0_quintiles.csv")
    cal = tab(res / "exp11_tuned_knn_calibration" / "TABLE_tuned_knn_and_calibration.csv", "method")
    few = pd.read_csv(res / "exp11_tuned_knn_calibration" / "TABLE_fewer_labelled_jets.csv")
    s11 = json.load(open(res / "exp11_tuned_knn_calibration" / "summary.json"))
    hl = tab(res / "exp12_highlevel_geometry" / "TABLE_highlevel_baselines.csv", "method")
    hscan = pd.read_csv(res / "exp12_highlevel_geometry" / "TABLE_npor_scans.csv")

    def pc(q, x, g):
        row = part[(part.quantity == q) & (part.score == x) & (part.given == g)]
        return float(row["rho_partial"].iloc[0]) if len(row) else np.nan

    k_land = s11["cv_landmarks"]["k_auc"]
    k_fit = s11["cv_fit_split"]["k_auc"]
    kscan = hscan[hscan.scan == "k"]
    lscan = hscan[hscan.scan == "lambda_pi"].set_index("value")
    hl_knn_cv = [m for m in hl.index if m.startswith("knn_landmarks_cv_k")][0]
    rec = {
        "seed": s,
        "encoder": NAMES.get(str(enc["parameter_count_effective_after_branch_pruning"]), "?"),
        "selection_b_jets": int(fin["total_b_jets"].iloc[0]),
        "geometry_dim": enc["geometry_dimension"],
        "lambda_pi": sel["lambda_pi"],
        "r_PF": sel["candidate_bank_diagnostics"]["participation_rank"],
        # main comparison
        "auc_orbital2": base.loc["npor_orbital2", "auc"],
        "auc_formula_K2": base.loc["npor_formula_K2", "auc"],
        "auc_knn32": base.loc["knn_landmarks_k32", "auc"],
        "auc_knn128": base.loc["knn_landmarks_k128", "auc"],
        "auc_logistic": base.loc["logistic_geometry", "auc"],
        "R70_formula_K2": base.loc["npor_formula_K2", "R70"],
        "R70_logistic": base.loc["logistic_geometry", "R70"],
        "auc_psd": ctrl.loc["npor_psd_published", "auc"],
        "spread_k_npor": spread.loc["k", "auc_npor_field_top_spread"],
        "spread_k_knn": spread.loc["k", "auc_knn_same_spread"],
        # exp10 B: potential controls
        "rPF_lambda0": pot.loc["lambda0", "r_PF"],
        "rPF_lambda_model": pot.loc["lambda_model", "r_PF"],
        "rPF_shuffledV": pot.loc["lambda_model_shuffledV", "r_PF"],
        "auc_formula_lambda0": pot.loc["lambda0", "auc_formula_round"],
        # exp10 A: interpretability controls
        "rho_Lxy_orbital2": a1b.loc["b_hadron_Lxy_mm", "npor_orbital2"],
        "rho_Lxy_logistic": a1b.loc["b_hadron_Lxy_mm", "logistic_geometry"],
        "rho_Lxy_GN2": a1b.loc["b_hadron_Lxy_mm", "GN2v01"] if "GN2v01" in a1b.columns else np.nan,
        "partial_Lxy_orbital2_given_logistic": pc("b_hadron_Lxy_mm", "npor_orbital2", "logistic_geometry"),
        "partial_Lxy_logistic_given_orbital2": pc("b_hadron_Lxy_mm", "logistic_geometry", "npor_orbital2"),
        "partial_ntracks_logistic_given_orbital2": pc("n_tracks", "logistic_geometry", "npor_orbital2"),
        "auc_q1_orbital2": quint.loc[0, "npor_orbital2"],
        "auc_q1_logistic": quint.loc[0, "logistic_geometry"],
        # exp11: tuned kNN, calibration, fewer labels
        "cv_k_landmarks": k_land,
        "cv_k_fitsplit": k_fit,
        "auc_knn_cv_landmarks": cal.loc[f"knn_landmarks_k{k_land}", "auc"],
        "R70_knn_cv_landmarks": cal.loc[f"knn_landmarks_k{k_land}", "R70"],
        "auc_knn_cv_fitsplit": cal.loc[f"knn_fitsplit_k{k_fit}", "auc"],
        "logloss_formula": cal.loc["npor_formula_K2", "log_loss"],
        "logloss_local_field": cal.loc["npor_local_field", "log_loss"],
        "logloss_knn_cv": cal.loc[f"knn_landmarks_k{k_land}", "log_loss"],
        "logloss_logistic": cal.loc["logistic_geometry", "log_loss"],
        "ece_formula": cal.loc["npor_formula_K2", "ece"],
        "ece_logistic": cal.loc["logistic_geometry", "ece"],
        "seconds_cv_landmarks": s11["cv_landmarks"]["seconds"],
    }
    for n, g in few.groupby("n_labelled"):
        rec[f"few{n}_npor"] = g["npor_auc"].mean()
        rec[f"few{n}_knn_cv"] = g["knn_cv_auc"].mean()
        rec[f"few{n}_logistic"] = g["logistic_auc"].mean()
    # exp12: unlearned geometry
    rec.update({
        "hl_auc_npor_lambda0.1": hl.loc["npor_formula_round_lambda0.1", "auc"],
        "hl_auc_npor_lambda0": hl.loc["npor_formula_round_lambda0", "auc"],
        "hl_auc_local_field": hl.loc["local_field", "auc"],
        "hl_auc_knn32": hl.loc["knn_landmarks_k32", "auc"],
        "hl_auc_knn_cv": hl.loc[hl_knn_cv, "auc"],
        "hl_auc_logistic": hl.loc["logistic_features", "auc"],
        "hl_auc_npor_all64": lscan.loc[0.1, "auc_formula_all"],
        "hl_rPF_lambda0": lscan.loc[0.0, "r_PF"],
        "hl_rPF_lambda0.1": lscan.loc[0.1, "r_PF"],
        "hl_rPF_k16": kscan.set_index("k").loc[16, "r_PF"],
        "hl_rPF_k128": kscan.set_index("k").loc[128, "r_PF"],
        "hl_spread_k_npor": float(np.ptp(kscan["auc_formula_round"].to_numpy(float))),
        "hl_spread_k_knn": float(np.ptp(kscan["auc_knn_same"].to_numpy(float))),
    })
    records.append(rec)

frame = pd.DataFrame(records)
frame.to_csv(OUT / "TABLE_v2_per_seed.csv", index=False)
summary = {}
for col in frame.columns:
    if col in ("seed", "encoder"):
        summary[col] = frame[col].tolist()
        continue
    v = frame[col].to_numpy(float)
    summary[col] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)),
                    "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}
json.dump(summary, open(OUT / "v2_summary.json", "w"), indent=2)
pd.set_option("display.width", 250)
print(frame.T.to_string(float_format=lambda x: f"{x:.4f}"))
