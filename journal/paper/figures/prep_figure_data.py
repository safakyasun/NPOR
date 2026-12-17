"""Copy and reduce the experiment outputs used by make_figures.py.

Sources (reference model, seed 42):
  exp16_lambda0_dev/TABLE_auc_vs_K.csv, TABLE_scans_lambda0.csv,
  TABLE_field_spectrum_main.csv                      (development jets)
  exp08_sensitivity/TABLE_sensitivity.csv            (potential-weight scan)
  exp15_locked_test/locked_test_per_jet.csv.gz       (locked test sample)
  exp13_synthetic_highauc/TABLE_highauc_runs.csv     (synthetic data)
Usage: python prep_figure_data.py E16_SEED42_DIR EXP08_SEED42_DIR EXP15_DIR EXP13_DIR
"""
import shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve

e16, e08, e15 = (Path(a) for a in sys.argv[1:4])
out = Path(__file__).resolve().parent / "data"
out.mkdir(exist_ok=True)
for name in ("TABLE_auc_vs_K.csv", "TABLE_scans_lambda0.csv", "TABLE_field_spectrum_main.csv"):
    shutil.copy(e16 / name, out / name)
shutil.copy(e08 / "TABLE_sensitivity.csv", out / "TABLE_sensitivity_exp08.csv")
shutil.copy(Path(sys.argv[4]) / "TABLE_highauc_runs.csv", out / "TABLE_synthetic_runs_exp13.csv")

pj = pd.read_csv(e15 / "locked_test_per_jet.csv.gz")
y = pj["y_b1_light0"].to_numpy(int)
orb = pj["main_orbital_rank1_index2"].to_numpy(float)
edges = np.linspace(np.quantile(orb, 0.001), np.quantile(orb, 0.999), 61)
hb, _ = np.histogram(orb[y == 1], bins=edges, density=True)
hl, _ = np.histogram(orb[y == 0], bins=edges, density=True)
pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "density_b": hb, "density_light": hl}).to_csv(
    out / "locked_orbital_hist.csv", index=False)
pd.DataFrame({"class": ["b", "light"],
              "median": [np.median(orb[y == 1]), np.median(orb[y == 0])],
              "q10": [np.quantile(orb[y == 1], .1), np.quantile(orb[y == 0], .1)],
              "q90": [np.quantile(orb[y == 1], .9), np.quantile(orb[y == 0], .9)]}).to_csv(
    out / "locked_orbital_quantiles.csv", index=False)
rows = []
grid = np.linspace(0.50, 0.95, 91)
for name in ("npor_main_formula", "npor_main_all_orbitals", "knn_cv", "logistic_geometry", "GN2v01"):
    fpr, tpr, _ = roc_curve(y, pj[name].to_numpy(float))
    for e in grid:
        i = np.searchsorted(tpr, e, side="left")
        f = fpr[min(i, len(fpr) - 1)]
        rows.append({"method": name, "eff_b": e, "rejection": (1.0 / f) if f > 0 else np.nan})
pd.DataFrame(rows).to_csv(out / "locked_rejection_curves.csv", index=False)
print("written to", out)
