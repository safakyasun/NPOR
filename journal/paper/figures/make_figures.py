"""Figures for the NPOR paper. Every number is read from the files in data/,
which prep_figure_data.py copies or reduces from the experiment outputs:

  dimension_scan.pdf       data/TABLE_auc_vs_K.csv              (exp16, seed 42, development)
  sensitivity.pdf          data/TABLE_scans_lambda0.csv          (exp16, seed 42, development)
                           data/TABLE_sensitivity_exp08.csv      (exp08, seed 42, potential scan)
  synthetic_validation.pdf data/TABLE_synthetic_runs_exp13.csv   (exp13, five draws per case)
  locked_test.pdf          data/locked_orbital_hist.csv, locked_orbital_quantiles.csv,
                           locked_rejection_curves.csv           (exp15, locked test sample)
The pipeline figure is drawn separately (pipeline.tex).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BLUE, ORANGE, AQUA, GREY, DARK = "#257de0", "#f47230", "#00b894", "#666666", "#191919"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.4,
    "lines.markersize": 4.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
LOGISTIC_DEV_SEED42 = 0.9532   # exp16 TABLE_metrics_lambda0.csv, logistic_geometry


def log2_axis(a, ticks):
    a.set_xscale("log", base=2)
    a.set_xticks(ticks)
    a.set_xticklabels([str(t) for t in ticks])


# ------------------------------------------------ dimension: AUC and kappa vs K
t = pd.read_csv(DATA / "TABLE_auc_vs_K.csv")
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
for setting, colour, marker, label in (("main", BLUE, "o", r"$\lambda_\pi=0$"),
                                        ("secondary", ORANGE, "s", r"$\lambda_\pi=0.1$")):
    s = t[t.setting == setting]
    ax[0].plot(s.K, s.auc, "-" + marker, color=colour, label=label)
    ax[1].plot(s.K, s.kappa, "-" + marker, color=colour, label=label)
a = ax[0]
a.axhline(LOGISTIC_DEV_SEED42, color=GREY, ls="--", lw=0.9)
a.text(1.05, LOGISTIC_DEV_SEED42 - 0.0004, "logistic regression on the same geometry",
       color=GREY, fontsize=7.5, va="top")
log2_axis(a, [1, 2, 4, 8, 16, 32, 64])
a.set_ylim(0.940, 0.955)
a.set_xlabel("orbitals kept, in order of field power")
a.set_ylabel("AUC of the spectral formula")
a.legend(loc="lower right"); a.set_title("(a)", loc="left", fontsize=9)
a = ax[1]
log2_axis(a, [1, 2, 4, 8, 16, 32, 64])
a.set_ylim(0.5, 1.0)
a.set_xlabel("orbitals kept, in order of field power")
a.set_ylabel(r"captured fraction of the field $\kappa$")
a.legend(loc="lower right"); a.set_title("(b)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(HERE / "dimension_scan.pdf"); plt.close(fig)

# ------------------------------------------------ sensitivity to k, n_L, lambda
sc = pd.read_csv(DATA / "TABLE_scans_lambda0.csv")
lam = pd.read_csv(DATA / "TABLE_sensitivity_exp08.csv")
lam = lam[lam.scan == "lambda_pi"].sort_values("lambda_pi")
fig, axs = plt.subplots(2, 2, figsize=(6.8, 4.6))
ax = axs.ravel()
for a, scan, xcol, xlabel, ticks, title in (
        (ax[0], "k", "k", "neighbours $k$", [16, 32, 64, 128], "(a)"),
        (ax[1], "landmarks", "landmarks", "landmarks $n_L$", None, "(b)")):
    s = sc[sc.scan == scan].sort_values(xcol)
    a.plot(s[xcol], s.auc_npor_field_top, "-o", color=BLUE, label="NPOR")
    a.plot(s[xcol], s.auc_knn_same, "-s", color=ORANGE, label="kNN, same neighbours")
    a.set_xscale("log", base=2)
    xt = ticks if ticks is not None else list(s[xcol])
    a.set_xticks(xt)
    a.set_xticklabels([str(v) if v < 10000 else f"{v/1000:.0f}k" for v in xt])
    a.set_ylim(0.940, 0.951); a.set_xlabel(xlabel); a.set_ylabel("AUC")
    a.set_title(title, loc="left", fontsize=9)
ax[0].legend(loc="lower right")
a = ax[2]
a.plot(lam.lambda_pi, lam.auc_npor_field_top, "-o", color=BLUE, label="NPOR")
a.set_ylim(0.940, 0.951); a.set_xlabel(r"potential weight $\lambda_\pi$"); a.set_ylabel("AUC")
a.set_title("(c)", loc="left", fontsize=9)
a = ax[3]
a.plot(lam.lambda_pi, lam.r_PF, "-o", color=BLUE)
a.set_ylim(0.8, 3.0); a.set_xlabel(r"potential weight $\lambda_\pi$")
a.set_ylabel(r"participation rank $r_{\mathrm{PF}}$")
a.set_title("(d)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(HERE / "sensitivity.pdf"); plt.close(fig)

# ------------------------------------------------ synthetic data at lambda = 0
runs = pd.read_csv(DATA / "TABLE_synthetic_runs_exp13.csv")
runs = runs[runs.operator == "lambda0"].copy()
runs["n"] = runs.case.str[-1].astype(int)
runs["shape"] = np.where(runs.case.str.startswith("hermite"), "polynomial", "other")
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
rng = np.random.default_rng(3)
a = ax[0]
for shape, colour, marker, dx in (("polynomial", BLUE, "o", -0.1), ("other", ORANGE, "s", 0.1)):
    s = runs[runs["shape"] == shape]
    a.plot(s.n + dx + rng.uniform(-0.04, 0.04, len(s)), s.r_PF, marker, color=colour,
           alpha=0.8, ms=4, label=shape)
a.plot([0.7, 3.3], [0.7, 3.3], ls="--", color=GREY, lw=0.9)
a.text(3.3, 3.32, "$r_{\\mathrm{PF}}$ = number of components", color=GREY, fontsize=7.5,
       ha="right", va="bottom")
a.set_xticks([1, 2, 3]); a.set_xlim(0.6, 3.4); a.set_ylim(0.7, 3.6)
a.set_xlabel("independent components of the log-likelihood ratio")
a.set_ylabel(r"participation rank $r_{\mathrm{PF}}$")
a.legend(loc="upper left"); a.set_title("(a)", loc="left", fontsize=9)
a = ax[1]
kept = [("auc_top1", "1"), ("auc_round_rPF", r"round($r_{\mathrm{PF}}$)"),
        ("auc_top8", "8"), ("auc_all64", "64")]
xpos = np.arange(len(kept))
for n, colour in ((1, AQUA), (2, BLUE), (3, ORANGE)):
    for shape, ls in (("polynomial", "-"), ("other", ":")):
        s = runs[(runs.n == n) & (runs["shape"] == shape)]
        a.plot(xpos, [s[c].mean() for c, _ in kept], ls, marker="o", color=colour, ms=3.5,
               label=f"{n} component{'s' if n > 1 else ''}" if shape == "polynomial" else None)
a.axhline(runs.oracle_auc.mean(), color=GREY, ls="--", lw=0.9)
a.text(3.0, runs.oracle_auc.mean() + 0.003, "AUC of the true ratio", color=GREY, fontsize=7.5,
       ha="right", va="bottom")
a.set_xticks(xpos); a.set_xticklabels([lab for _, lab in kept])
a.set_xlabel("orbitals kept, in order of field power")
a.set_ylabel("AUC of the spectral formula"); a.set_ylim(0.74, 0.97)
a.plot([], [], "-", color=GREY, label="polynomial shape")
a.plot([], [], ":", color=GREY, label="other shape")
a.legend(loc="lower right", fontsize=7.5, ncol=2); a.set_title("(b)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(HERE / "synthetic_validation.pdf"); plt.close(fig)

# ------------------------------------------------ locked test sample
h = pd.read_csv(DATA / "locked_orbital_hist.csv")
qn = pd.read_csv(DATA / "locked_orbital_quantiles.csv").set_index("class")
rc = pd.read_csv(DATA / "locked_rejection_curves.csv")
scale = 1e3
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.7))
a = ax[0]
mid = 0.5 * (h.lo + h.hi) * scale
a.step(mid, h.density_light / scale, where="mid", color=ORANGE, label="light jets")
a.step(mid, h.density_b / scale, where="mid", color=BLUE, label="$b$ jets")
for cls, colour in (("light", ORANGE), ("b", BLUE)):
    a.axvline(qn.loc[cls, "median"] * scale, color=colour, ls="--", lw=0.9)
a.set_yscale("log"); a.set_ylim(bottom=1e-2)
a.set_xlabel(r"decision orbital $\phi_2(x)$ $(\times 10^{-3})$")
a.set_ylabel("density (normalised)")
a.legend(loc="upper right"); a.set_title("(a)", loc="left", fontsize=9)
a = ax[1]
styles = [("GN2v01", DARK, "-", "GN2 (ATLAS)"),
          ("logistic_geometry", GREY, "-", "logistic regression"),
          ("knn_cv", ORANGE, "-", "kNN, $k$ by cross-validation"),
          ("npor_main_all_orbitals", AQUA, "--", "NPOR, all 64 orbitals"),
          ("npor_main_formula", BLUE, "-", "NPOR, one orbital")]
for name, colour, ls, label in styles:
    s = rc[rc.method == name]
    a.plot(s.eff_b, s.rejection, ls, color=colour, label=label, lw=1.2)
a.set_yscale("log"); a.set_xlim(0.5, 0.95); a.set_ylim(5, 2e4)
a.set_xlabel("$b$-jet efficiency"); a.set_ylabel("light-jet rejection")
a.legend(loc="upper right", fontsize=7); a.set_title("(b)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(HERE / "locked_test.pdf"); plt.close(fig)
print("figures written")
