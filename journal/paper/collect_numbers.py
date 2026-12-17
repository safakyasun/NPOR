"""Collect every number used in the paper into numbers.json and NUMBERS.md."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

# Usage: python collect_numbers.py RESULTS_DIR OUTPUT_DIR
# RESULTS_DIR is journal/results of the repository.
RES, OUTDIR = Path(sys.argv[1]), Path(sys.argv[2])
OUTDIR.mkdir(parents=True, exist_ok=True)
V2 = RES / "journal_results_v2"
E16 = RES / "journal_results_v2"
E15 = RES / "journal_results_v2" / "seed_42" / "exp15_locked_test"
PER = RES / "aggregate" / "TABLE_v2_per_seed.csv"
S = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
out, lines = {}, []

def put(key, value, note=""):
    out[key] = value
    lines.append(f"{key:45s} {value}   {note}")

def ms(v, d):
    v = np.asarray(v, float)
    return f"{v.mean():.{d}f}+-{v.std(ddof=1):.{d}f}", f"{v.min():.{d}f}-{v.max():.{d}f}"

per = pd.read_csv(PER).set_index("seed").loc[S]

# ---------------- development, ten runs ---------------------------------
rows = []
for s in S:
    d = E16 / f"seed_{s}/exp16_lambda0_dev"
    m = pd.read_csv(d / "TABLE_metrics_lambda0.csv").set_index("method")
    n = pd.read_csv(d / "TABLE_npor_lambda0.csv").set_index("setting")
    sp = pd.read_csv(d / "TABLE_spread_lambda0.csv").set_index("scan")
    ag = pd.read_csv(d / "TABLE_main_orbital_agreement.csv")
    a_all = ag[ag.jets == "all"].set_index("with").abs_spearman
    tb = pd.read_csv(d / "TABLE_truth_lambda0_b_jets.csv").set_index("quantity")
    tl = pd.read_csv(d / "TABLE_truth_lambda0_light_jets.csv").set_index("quantity")
    q = pd.read_csv(d / "TABLE_sd0_quintiles_lambda0.csv").set_index("quintile")
    b6 = pd.read_csv(V2 / f"seed_{s}/exp06_baselines_correlation/TABLE_baselines.csv").set_index("method")
    r = {"seed": s}
    for lab, meth in (("m", "npor_main_formula"), ("mall", "npor_main_all_orbitals"),
                      ("s", "npor_secondary_formula"), ("sall", "npor_secondary_all_orbitals"),
                      ("log16", "logistic_geometry")):
        r[f"auc_{lab}"] = m.loc[meth, "auc"]; r[f"R70_{lab}"] = m.loc[meth, "R70"]
        r[f"ll_{lab}"] = m.loc[meth, "log_loss"]; r[f"ece_{lab}"] = m.loc[meth, "ece"]
    r.update(r0=n.loc["main", "r_PF"], r01=n.loc["secondary", "r_PF"], K0=n.loc["main", "K_round"],
             K01=n.loc["secondary", "K_round"], lead0=str(n.loc["main", "leading_orbitals"]),
             lead01=str(n.loc["secondary", "leading_orbitals"]),
             kappa0=n.loc["main", "share_of_field_variance_kept"],
             q0=n.loc["main", "share_of_projected_power_kept"],
             kappa_all=n.loc["main", "share_of_field_variance_all_orbitals"],
             ks0=sp.loc["k", "auc_npor_field_top_spread"], ks_knn=sp.loc["k", "auc_knn_same_spread"],
             ls0=sp.loc["landmarks", "auc_npor_field_top_spread"], ls_knn=sp.loc["landmarks", "auc_knn_same_spread"],
             rks=sp.loc["k", "r_PF_spread"], rls=sp.loc["landmarks", "r_PF_spread"],
             agree_model2=a_all["model_orbital2"], agree_logit=a_all["logistic_geometry"],
             agree_sd0=a_all["top3_abs_sd0"],
             b_Lxy=tb.loc["b_hadron_Lxy_mm", "npor_main_orbital"], b_BC=tb.loc["n_fromBC", "npor_main_orbital"],
             b_HF=tb.loc["n_heavy_flavour", "npor_main_orbital"], b_prim=tb.loc["n_primary", "npor_main_orbital"],
             b_pu=tb.loc["n_pileup", "npor_main_orbital"], b_ntrk=tb.loc["n_tracks", "npor_main_orbital"],
             l_ntrk=tl.loc["n_tracks", "npor_main_orbital"], l_pu=tl.loc["n_pileup", "npor_main_orbital"],
             l_sec=tl.loc["n_otherSecondary", "npor_main_orbital"], l_pt=tl.loc["jet_pt_GeV", "npor_main_orbital"],
             l_sd0_ntrk=tl.loc["n_tracks", "top3_abs_sd0"], l_log_ntrk=tl.loc["n_tracks", "logistic_geometry"],
             b_Lxy_log=tb.loc["b_hadron_Lxy_mm", "logistic_geometry"],
             q1_npor=q.loc[1, "npor_main_formula"], q1_log=q.loc[1, "logistic_geometry"],
             q5_npor=q.loc[5, "npor_main_formula"], q5_log=q.loc[5, "logistic_geometry"],
             auc_knn32=per.loc[s, "auc_knn32"], auc_knn128=per.loc[s, "auc_knn128"],
             auc_cv=per.loc[s, "auc_knn_cv_landmarks"], auc_log=per.loc[s, "auc_logistic"],
             R70_cv=per.loc[s, "R70_knn_cv_landmarks"], R70_log=per.loc[s, "R70_logistic"],
             ll_cv=per.loc[s, "logloss_knn_cv"], ll_log=per.loc[s, "logloss_logistic"],
             ece_log=per.loc[s, "ece_logistic"],
             R70_knn32=b6.loc["knn_landmarks_k32", "R70"] if "knn_landmarks_k32" in b6.index else np.nan,
             auc_gn2=b6.loc["GN2v01", "auc"] if "GN2v01" in b6.index else np.nan,
             auc_dl1=b6.loc["DL1dv01", "auc"] if "DL1dv01" in b6.index else np.nan,
             cv_k=per.loc[s, "cv_k_landmarks"], dim=per.loc[s, "geometry_dim"], enc=per.loc[s, "encoder"],
             rPF0_v2=per.loc[s, "rPF_lambda0"], rPF01_v2=per.loc[s, "rPF_lambda_model"],
             rPFshuf=per.loc[s, "rPF_shuffledV"],
             part_Lxy_o_given_log=per.loc[s, "partial_Lxy_orbital2_given_logistic"],
             part_Lxy_log_given_o=per.loc[s, "partial_Lxy_logistic_given_orbital2"],
             part_ntrk_log_given_o=per.loc[s, "partial_ntracks_logistic_given_orbital2"],
             rho_Lxy_log_v2=per.loc[s, "rho_Lxy_logistic"], rho_Lxy_gn2=per.loc[s, "rho_Lxy_GN2"])
    rows.append(r)
dev = pd.DataFrame(rows).set_index("seed")
dev.to_csv(OUTDIR / "dev_per_seed.csv")
for c, dgt in [("auc_m", 4), ("auc_mall", 4), ("auc_s", 4), ("auc_sall", 4), ("auc_knn32", 4), ("auc_knn128", 4),
               ("auc_cv", 4), ("auc_log", 4), ("auc_gn2", 4), ("auc_dl1", 4),
               ("R70_m", 0), ("R70_mall", 0), ("R70_s", 0), ("R70_knn32", 0), ("R70_cv", 0), ("R70_log", 0),
               ("ll_m", 3), ("ll_mall", 3), ("ll_s", 3), ("ll_cv", 3), ("ll_log", 3),
               ("ece_m", 3), ("ece_mall", 3), ("ece_s", 3), ("ece_log", 3), ("ece_log16", 3),
               ("r0", 2), ("r01", 2), ("rPFshuf", 2), ("kappa0", 3), ("q0", 3), ("kappa_all", 3),
               ("ks0", 4), ("ks_knn", 4), ("ls0", 4), ("ls_knn", 4), ("rks", 3), ("rls", 3),
               ("agree_model2", 3), ("agree_logit", 3), ("agree_sd0", 2),
               ("b_Lxy", 2), ("b_BC", 2), ("b_HF", 2), ("b_prim", 2), ("b_pu", 2), ("b_ntrk", 2),
               ("l_ntrk", 2), ("l_pu", 2), ("l_sec", 2), ("l_pt", 2), ("l_sd0_ntrk", 2), ("l_log_ntrk", 2),
               ("b_Lxy_log", 2), ("rho_Lxy_log_v2", 2), ("rho_Lxy_gn2", 2),
               ("part_Lxy_o_given_log", 2), ("part_Lxy_log_given_o", 2), ("part_ntrk_log_given_o", 2),
               ("q1_npor", 2), ("q1_log", 2), ("q5_npor", 3), ("q5_log", 3)]:
    m_, r_ = ms(dev[c], dgt)
    put(f"dev.{c}.mean_sd", m_); put(f"dev.{c}.range", r_)
for a, b in [("auc_knn128", "auc_m"), ("auc_cv", "auc_m"), ("auc_log", "auc_m"), ("auc_mall", "auc_m"),
             ("auc_s", "auc_m"), ("q1_log", "q1_npor"), ("q5_log", "q5_npor")]:
    d = dev[a] - dev[b]
    put(f"dev.diff.{a}-{b}", f"mean {d.mean():.4f} range {d.min():.4f}..{d.max():.4f} n_pos {int((d>0).sum())}")
put("dev.npor_above_knn32_runs", int((dev.auc_m > dev.auc_knn32).sum()))
put("dev.fewer_vs_cv_pct", f"mean {100*((dev.R70_cv-dev.R70_m)/dev.R70_cv).mean():.0f} range {100*((dev.R70_cv-dev.R70_m)/dev.R70_cv).min():.0f}..{100*((dev.R70_cv-dev.R70_m)/dev.R70_cv).max():.0f}")
put("dev.fewer_vs_log_pct", f"mean {100*((dev.R70_log-dev.R70_m)/dev.R70_log).mean():.0f} range {100*((dev.R70_log-dev.R70_m)/dev.R70_log).min():.0f}..{100*((dev.R70_log-dev.R70_m)/dev.R70_log).max():.0f}")
put("dev.K0_all_one", bool((dev.K0 == 1).all())); put("dev.lead0_all_2", bool((dev.lead0 == "2").all()))
put("dev.K01", ",".join(str(int(x)) for x in dev.K01))
put("dev.cv_k", ",".join(str(int(x)) for x in dev.cv_k))
put("dev.r0_matches_v2", float((dev.r0 - dev.rPF0_v2).abs().max()))
put("dev.corr_seed_l_ntrk_vs_agree_sd0_light", "see light agreement below")

# ---------------- locked test ---------------------------------------------
summ = json.loads((E15 / "locked_test_summary.json").read_text())
for k in ("test_jets", "test_b", "test_light", "test_events", "knn_cv_k"):
    put(f"test.{k}", summ[k])
for k, v in summ["seconds"].items():
    put(f"test.seconds.{k}", v)
put("test.cpu", summ["hardware"]["cpu_model"])
tp = pd.read_csv(E15 / "TABLE_locked_performance.csv").set_index("method")
for meth in tp.index:
    put(f"test.{meth}", f"auc {tp.loc[meth,'auc']:.4f} R60 {tp.loc[meth,'R60']:.0f} R70 {tp.loc[meth,'R70']:.0f} "
                        f"[{tp.loc[meth,'R70_lo68']:.0f},{tp.loc[meth,'R70_hi68']:.0f}] R77 {tp.loc[meth,'R77']:.1f} "
                        f"R85 {tp.loc[meth,'R85']:.1f} ll {tp.loc[meth,'log_loss']:.3f} ece {tp.loc[meth,'ece']:.3f}")
tn = pd.read_csv(E15 / "TABLE_locked_npor.csv").set_index("setting")
for sset in tn.index:
    put(f"test.npor.{sset}", "; ".join(f"{c}={tn.loc[sset,c]}" for c in tn.columns))
tb = pd.read_csv(E15 / "TABLE_locked_bootstrap.csv")
for _, r in tb.iterrows():
    put(f"test.boot.{r.a}-{r.b}", f"{r.delta_auc:.4f} ci95 {r.ci95} p_pos {r.p_positive}")
for j in ("b_jets", "light_jets"):
    t = pd.read_csv(E15 / f"TABLE_locked_truth_{j}.csv").set_index("quantity")
    for qn in t.index:
        put(f"test.truth.{j}.{qn}", " ".join(f"{c}={t.loc[qn,c]:.3f}" for c in t.columns if c != "n"))
pj = pd.read_csv(E15 / "locked_test_per_jet.csv.gz")
o = "main_orbital_rank1_index2"
for y, nm in ((1, "b"), (0, "light")):
    v = pj.loc[pj.y_b1_light0 == y, o]
    put(f"test.orbital2.{nm}.median_q10_q90", f"{v.median():.5f} {v.quantile(.1):.5f} {v.quantile(.9):.5f}")

(OUTDIR / "numbers.json").write_text(json.dumps(out, indent=1, default=str))
(OUTDIR / "NUMBERS.md").write_text("\n".join(lines))
print("\n".join(lines))
