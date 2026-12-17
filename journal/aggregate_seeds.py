"""Collect the retraining-stability numbers from the seed runs.

Usage: python aggregate_seeds.py RESULTS_DIR OUTPUT_DIR
RESULTS_DIR holds journal_results/seed_N and runs/seed_N as packed on lxplus.
Writes TABLE_seed_stability.csv (one row per seed) and seed_summary.json
(mean and standard deviation over the seeds).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = sorted(int(p.name.split("_")[1]) for p in (ROOT / "journal_results").glob("seed_*"))


def rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def by_key(path, key):
    return {r[key]: r for r in rows(path)}


def f(x):
    return float(x)


records = []
for seed in SEEDS:
    run = ROOT / "runs" / f"seed_{seed}"
    res = ROOT / "journal_results" / f"seed_{seed}"
    enc = json.load(open(run / "selected_self_configuring_encoder.json"))
    sel = json.load(open(run / "selected_derivative_gated_dimension.json"))
    diag = sel["candidate_bank_diagnostics"]
    screen = {r["hidden"] + "/" + r["geometry"] + "/" + r["depth"] + "/" + r["heads"] + "/" + r["steps"]: r["name"]
              for r in rows(run / "architecture_screen.csv")}
    arch_key = "/".join(str(enc[k]) for k in ("hidden_dimension", "geometry_dimension", "geometry_depth",
                                              "attention_heads", "sequential_steps"))
    spec = rows(res / "exp05_dimension_optimum" / "field_spectrum.csv")
    summ = json.load(open(res / "exp05_dimension_optimum" / "summary.json"))
    base = by_key(res / "exp06_baselines_correlation" / "TABLE_baselines.csv", "method")
    ctrl = by_key(res / "exp03_controls" / "TABLE_equal_dimension_controls.csv", "method")
    spread = by_key(res / "exp08_sensitivity" / "TABLE_spread.csv", "scan")
    tb = by_key(res / "exp09_orbital_truth" / "TABLE_truth_correlations_b_jets.csv", "quantity")
    tl = by_key(res / "exp09_orbital_truth" / "TABLE_truth_correlations_light_jets.csv", "quantity")
    rec = {
        "seed": seed,
        "encoder": screen.get(arch_key, arch_key),
        "encoder_parameters": enc["parameter_count_effective_after_branch_pruning"],
        "geometry_dimension": enc["geometry_dimension"],
        "max_adjacency_power": enc["sequential_steps"],
        "eval_jets": json.load(open(res / "exp06_baselines_correlation" / "summary.json"))["eval_jets"],
        "lambda_pi": sel["lambda_pi"],
        "K_repository_rule": sel["selected_K"],
        "r_PF": diag["participation_rank"],
        "K_round_rPF": max(1, int(round(diag["participation_rank"]))),
        "bootstrap_K_mode_fraction": diag["bootstrap_K_mode_fraction"],
        "field_order_top3": "-".join(str(o) for o in summ["landmark_field"]["field_order_top10_one_based"][:3]),
        "kappa_orbitals_1_2": f(spec[1]["kappa_absolute"]),
        "kappa_bank64": summ["landmark_field"]["bank_captures_fraction_of_total_field"],
        "auc_orbital1": f(base["npor_orbital1"]["auc"]),
        "auc_orbital2": f(base["npor_orbital2"]["auc"]),
        "auc_formula_K2": f(base["npor_formula_K2"]["auc"]),
        "auc_formula_K3": f(base["npor_formula_K3"]["auc"]),
        "auc_psd_published": f(ctrl["npor_psd_published"]["auc"]),
        "auc_local_field": f(base["knn_field_landmarks"]["auc"]),
        "auc_knn32": f(base["knn_landmarks_k32"]["auc"]),
        "auc_knn128": f(base["knn_landmarks_k128"]["auc"]),
        "auc_logistic": f(base["logistic_geometry"]["auc"]),
        "auc_bottleneck3": f(ctrl["linear_bottleneck_3d_logistic"]["auc"]),
        "auc_pca3": f(ctrl["pca_3d_logistic"]["auc"]),
        "auc_high_level": f(ctrl["high_level_observables_logistic"]["auc"]),
        "R70_formula_K2": f(base["npor_formula_K2"]["R70"]),
        "R70_knn128": f(base["knn_landmarks_k128"]["R70"]),
        "R70_logistic": f(base["logistic_geometry"]["R70"]),
        "delta_logistic_vs_formula_K2": f(base["logistic_geometry"]["delta_auc_vs_formula_K2"]),
        "spread_k_npor": f(spread["k"]["auc_npor_field_top_spread"]),
        "spread_k_knn": f(spread["k"]["auc_knn_same_spread"]),
        "spread_landmarks_npor": f(spread["landmarks"]["auc_npor_field_top_spread"]),
        "spread_landmarks_knn": f(spread["landmarks"]["auc_knn_same_spread"]),
        "spread_lambda_npor": f(spread["lambda_pi"]["auc_npor_field_top_spread"]),
        "rho_b_Lxy_orbital1": f(tb["b_hadron_Lxy_mm"]["rho_orbital1"]),
        "rho_b_Lxy_orbital2": f(tb["b_hadron_Lxy_mm"]["rho_orbital2"]),
        "rho_b_orbital1_resid_n_tracks": f(tb["n_tracks"]["rho_orbital1_not_in_2"]),
        "rho_b_orbital1_resid_pt": f(tb["jet_pt_GeV"]["rho_orbital1_not_in_2"]),
        "rho_light_orbital1_resid_pt": f(tl["jet_pt_GeV"]["rho_orbital1_not_in_2"]),
    }
    records.append(rec)

with open(OUT / "TABLE_seed_stability.csv", "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

summary = {"seeds": SEEDS}
for key, value in records[0].items():
    if isinstance(value, (int, float)) and key != "seed":
        vals = np.array([r[key] for r in records], dtype=float)
        summary[key] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
                        "min": float(vals.min()), "max": float(vals.max())}
    elif key != "seed":
        summary[key] = [r[key] for r in records]
json.dump(summary, open(OUT / "seed_summary.json", "w"), indent=2)

for r in records:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
