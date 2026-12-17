#!/usr/bin/env python3
"""
Experiment 14 - b, c and light jets: does the decision need a second
coordinate, and does that coordinate follow different physics?

For three classes the Bayes decision needs C-1 = 2 log-likelihood ratios,
log p(b)/p(light) and log p(c)/p(light). NPOR's graph, class posterior and
potential already work for C classes; this script adds the two class fields,
projects both onto the same orbitals and measures:

  r_b, r_c        participation rank of each field
  r_joint         participation rank of the two fields together (each field
                  normalised to unit power, powers added per orbital)
  rank_2          effective rank of the 64x2 matrix of projection
                  coefficients: ~1 if both fields lie on the same orbitals,
                  ~2 if they need different orbitals
  top orbitals    of each field, by power

The physical reading uses simulation truth: correlations of the leading
orbitals with the b-hadron and c-hadron flight distances and with the
number of tracks from b and from c decays, in b, c and light jets. The same
correlations are computed for the two log-ratios of a multinomial logistic
regression on the same geometry (the control a referee will ask for).

Performance on the same jets: NPOR (spectral formula), kNN (k = 32, 128),
multinomial logistic regression, and the stored GN2v01 and DL1dv01
probabilities: pairwise AUCs (b-light, b-c, c-light), multiclass log-loss,
and light and c rejection of the b discriminant
D_b = log p_b / (f_c p_c + (1 - f_c) p_light) at 70% and 77% b efficiency.

Geometry: the frozen model (trained on b and light jets only). c jets are
encoded with the same frozen encoder and metric map. Landmark c jets come
from events of the training roles; evaluation c jets from events of the
WP-validation role and from events that no role used; events of the locked
test role are excluded. Nothing here opens the locked test.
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
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from npor_journal.orbital_io import FrozenNPOR, TEST_ROLE
from exp08_sensitivity import stratified_subset
from exp09_orbital_truth import read_rows

LIGHT, BOTTOM, CHARM = 0, 1, 2          # internal class codes
RAW = {0: LIGHT, 5: BOTTOM, 4: CHARM}   # HadronConeExclTruthLabelID -> code
EVAL_ROLE = "wp_validation"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--truth-h5", default=None)
    p.add_argument("--per-class-landmarks", type=int, default=2000)
    p.add_argument("--per-class-fit", type=int, default=8000)
    p.add_argument("--max-eval-c", type=int, default=12000)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1])
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--k-max", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp14_three_class")
    return p.parse_args(argv)


# ---------------------------------------------------------------- data ----
def charm_rows(h5_file, train_events, eval_events, test_events, rng, n_land, n_fit, n_eval):
    from por_hep.atlas_jetset import (PAPER_TTBAR_ABS_ETA_MAX, PAPER_TTBAR_PT_MAX_MEV,
                                      PAPER_TTBAR_PT_MIN_MEV)
    with h5py.File(h5_file, "r") as f:
        jets = f["jets"]
        label = np.asarray(jets.fields("HadronConeExclTruthLabelID")[:], int)
        pt = np.asarray(jets.fields("pt_btagJes")[:], float)
        eta = np.asarray(jets.fields("eta_btagJes")[:], float)
        events = np.asarray(jets.fields("eventNumber")[:], np.int64)
    ok = ((label == 4) & np.isfinite(pt) & np.isfinite(eta) & (pt > PAPER_TTBAR_PT_MIN_MEV)
          & (pt < PAPER_TTBAR_PT_MAX_MEV) & (np.abs(eta) < PAPER_TTBAR_ABS_ETA_MAX))
    in_test = np.isin(events, test_events)
    in_train = np.isin(events, train_events)
    in_eval = np.isin(events, eval_events)
    pool_train = np.flatnonzero(ok & in_train & ~in_test)
    pool_eval = np.flatnonzero(ok & ~in_train & ~in_test)   # WP-validation or unused events
    if len(pool_train) < n_land + 10 or len(pool_eval) < 50:
        raise RuntimeError(f"too few c jets: train pool {len(pool_train)}, eval pool {len(pool_eval)}")
    pick = rng.permutation(pool_train)
    land = np.sort(pick[:n_land])
    fit = np.sort(pick[n_land:n_land + n_fit])
    ev = np.sort(rng.permutation(pool_eval)[:n_eval])
    counts = {"c_pool_train_events": int(len(pool_train)), "c_pool_eval": int(len(pool_eval)),
              "c_eval_from_wp_validation_events": int(np.isin(events[ev], eval_events).sum())}
    return land, fit, ev, counts


def encode_rows(frozen, rows):
    from por_hep.structured_tracks import H5StructuredTrackSource
    rows = np.asarray(rows, np.int64)
    with H5StructuredTrackSource(frozen.h5_file, rows,
                                 max_tracks=int(frozen.bundle["max_tracks"])) as source:
        encoded = frozen.encoder.encode_source(source, np.arange(len(rows)),
                                               batch_size=frozen.read_batch_size)["geometry"]
    X = frozen.adapter.transform(encoded)
    return np.asarray(frozen.model.neural_geometry_.transform(X), float)


def stored_scores(h5_file, rows):
    with h5py.File(h5_file, "r") as f:
        jets = read_rows(f["jets"], np.asarray(rows, np.int64),
                         ["GN2v01_pb", "GN2v01_pc", "GN2v01_pu",
                          "DL1dv01_pb", "DL1dv01_pc", "DL1dv01_pu"])
    out = {}
    for tagger in ("GN2v01", "DL1dv01"):
        keys = [f"{tagger}_pu", f"{tagger}_pb", f"{tagger}_pc"]
        if all(k in jets for k in keys):
            P = np.column_stack([np.asarray(jets[k], float) for k in keys])
            P = np.clip(P, 1e-9, None)
            out[tagger] = P / P.sum(axis=1, keepdims=True)
    return out


def truth_table(h5_file, rows):
    rows = np.asarray(rows, np.int64)
    with h5py.File(h5_file, "r") as f:
        jets = read_rows(f["jets"], rows, ["pt"])
        trk = read_rows(f["tracks"], rows, ["valid", "ftagTruthOriginLabel"])
        had = read_rows(f["truth_hadrons"], rows, ["valid", "pdgId", "pt", "Lxy"]) \
            if "truth_hadrons" in f else {}
    t = pd.DataFrame(index=np.arange(len(rows)))
    if "pt" in jets:
        t["jet_pt_GeV"] = np.asarray(jets["pt"], float) / 1000.0
    if "valid" in trk:
        valid = trk["valid"].astype(bool)
        t["n_tracks"] = valid.sum(axis=1)
        if "ftagTruthOriginLabel" in trk:
            origin = np.where(valid, trk["ftagTruthOriginLabel"], -1)
            t["n_fromB"] = (origin == 3).sum(axis=1)
            t["n_fromBC"] = (origin == 4).sum(axis=1)
            t["n_fromC"] = (origin == 5).sum(axis=1)
    if had and "valid" in had:
        pdg = np.abs(np.asarray(had["pdgId"], np.int64))
        heavy = lambda q: ((pdg // 100) % 10 == q) | ((pdg // 1000) % 10 == q)
        hv = had["valid"].astype(bool)
        for name, mask in (("b_hadron", hv & heavy(5)), ("c_hadron", hv & heavy(4) & ~heavy(5))):
            hpt = np.where(mask, had["pt"], -np.inf)
            lead = np.argmax(hpt, axis=1)
            has = mask.any(axis=1)
            t[f"{name}_Lxy_mm"] = np.where(has, had["Lxy"][np.arange(len(rows)), lead], np.nan)
    return t


# ---------------------------------------------------------------- spectral -
def spectral_three_class(X_land, y_land, X_eval, k, lam, k_max, seed):
    from por_core.graph import build_self_tuning_graph, query_affinities_sparse
    from por_core.information import (class_priors, leave_one_out_kernel_posterior,
                                      posterior_from_affinities,
                                      predictive_information_potential)
    from por_core.operator import solve_por_eigensystem
    from por_core.orbitals import extend_orbitals
    graph = build_self_tuning_graph(X_land, n_neighbors=k, scale_neighbor=max(2, k // 2))
    priors = class_priors(y_land, n_classes=3)
    post = np.clip(leave_one_out_kernel_posterior(graph.W, y_land, priors, lambda0=1.0), 1e-12, None)
    V = np.asarray(predictive_information_potential(post, priors).V, float)
    eig = solve_por_eigensystem(graph.W, graph.degree, V, n_components=k_max,
                                alpha=1.0, beta=lam, random_state=seed)
    phi, ev = np.asarray(eig.phi, float), np.asarray(eig.eigenvalues, float)
    D = np.asarray(graph.degree, float)
    fields = {"b": np.log(post[:, BOTTOM] / priors[BOTTOM]) - np.log(post[:, LIGHT] / priors[LIGHT]),
              "c": np.log(post[:, CHARM] / priors[CHARM]) - np.log(post[:, LIGHT] / priors[LIGHT])}
    norm = np.sqrt(np.sum(D[:, None] * phi * phi, axis=0))
    proj = {}
    for name, f in fields.items():
        mean = float(np.sum(D * f) / D.sum())
        centred = f - mean
        alpha = (phi.T @ (D * centred)) / norm
        power = alpha ** 2
        proj[name] = {"mean": mean, "centred": centred, "alpha": alpha, "power": power,
                      "total": float(np.sum(D * centred ** 2)),
                      "r": float(1.0 / np.sum((power / power.sum()) ** 2)),
                      "order": np.argsort(-power, kind="stable")}
    joint = proj["b"]["power"] / proj["b"]["power"].sum() + proj["c"]["power"] / proj["c"]["power"].sum()
    q = joint / joint.sum()
    A = np.column_stack([proj["b"]["alpha"] / np.linalg.norm(proj["b"]["alpha"]),
                         proj["c"]["alpha"] / np.linalg.norm(proj["c"]["alpha"])])
    sv = np.linalg.svd(A, compute_uv=False)
    rank_2 = float(sv.sum() ** 2 / np.sum(sv ** 2))
    Aq, dq = query_affinities_sparse(graph, X_eval)
    post_ev = np.clip(posterior_from_affinities(Aq, y_land, priors, lambda0=1.0), 1e-12, None)
    V_ev = np.asarray(predictive_information_potential(post_ev, priors).V, float)
    Phi_ev, stable = extend_orbitals(Aq, dq, phi, ev, V_ev, alpha=1.0, beta=lam,
                                     denominator_floor=1e-5)
    return {"phi": phi, "degree": D, "proj": proj, "r_joint": float(1.0 / np.sum(q ** 2)),
            "joint_order": np.argsort(-joint, kind="stable"), "rank_2": rank_2,
            "cos_b_c": float(abs(A[:, 0] @ A[:, 1])),
            "Phi_eval": np.asarray(Phi_ev, float), "post_eval": post_ev, "priors": priors}


def formula(stage, name, cols):
    cols = np.sort(np.asarray(cols, int))
    p = stage["proj"][name]
    root = np.sqrt(stage["degree"])
    coef, *_ = np.linalg.lstsq(stage["phi"][:, cols] * root[:, None], p["centred"] * root, rcond=None)
    return stage["Phi_eval"][:, cols] @ coef + p["mean"]


def probs_from_log_ratios(lb, lc, priors):
    logits = np.column_stack([np.zeros_like(lb), lb + np.log(priors[BOTTOM] / priors[LIGHT]),
                              lc + np.log(priors[CHARM] / priors[LIGHT])])
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    return P / P.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- metrics --
def rejection(signal_scores, background_scores, eff):
    cut = np.quantile(signal_scores, 1.0 - eff)
    passed = np.mean(background_scores >= cut)
    return float(1.0 / passed) if passed > 0 else float("inf")


def metrics(name, P, y, f_c=0.018):
    P = np.clip(P, 1e-9, None)
    P = P / P.sum(axis=1, keepdims=True)
    lr_b = np.log(P[:, BOTTOM] / P[:, LIGHT])
    lr_c = np.log(P[:, CHARM] / P[:, LIGHT])
    lr_bc = np.log(P[:, BOTTOM] / P[:, CHARM])
    pair = lambda a, b, s: roc_auc_score((y[np.isin(y, [a, b])] == a).astype(int), s[np.isin(y, [a, b])])
    Db = np.log(P[:, BOTTOM] / (f_c * P[:, CHARM] + (1 - f_c) * P[:, LIGHT]))
    out = {"method": name,
           "auc_b_vs_light": pair(BOTTOM, LIGHT, lr_b),
           "auc_c_vs_light": pair(CHARM, LIGHT, lr_c),
           "auc_b_vs_c": pair(BOTTOM, CHARM, lr_bc),
           "log_loss_3class": float(log_loss(y, P, labels=[0, 1, 2]))}
    for eff in (0.70, 0.77):
        tag = int(round(eff * 100))
        out[f"Rlight_{tag}"] = rejection(Db[y == BOTTOM], Db[y == LIGHT], eff)
        out[f"Rc_{tag}"] = rejection(Db[y == BOTTOM], Db[y == CHARM], eff)
    return out


# ---------------------------------------------------------------- main -----
def main(argv=None):
    args = parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    rng = np.random.default_rng(args.seed)
    truth_h5 = args.truth_h5 or args.h5_file

    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    ds = frozen.dataset
    roles = {r: np.asarray(i, int) for r, i in frozen.splits.items()
             if r not in ("sampled_source_rows", "sampled_event_numbers")}
    test_events = np.unique(ds.group_id[roles[TEST_ROLE]])
    eval_events = np.unique(ds.group_id[roles[EVAL_ROLE]])
    train_events = np.unique(np.concatenate([ds.group_id[i] for r, i in roles.items()
                                             if r not in (TEST_ROLE, EVAL_ROLE)]))

    # b and light: landmarks from the model's own landmarks, fit and eval from roles
    core = frozen.model.core_
    X_bl, y_bl = np.asarray(core.base.graph.X, float), np.asarray(core.base.y, int)
    idx = np.concatenate([rng.choice(np.flatnonzero(y_bl == c), args.per_class_landmarks, replace=False)
                          for c in (0, 1)])
    U_fit_bl, y_fit_bl, _, _ = frozen.geometry("derivative_gate", args.cache)
    U_ev_bl, y_ev_bl, _, rows_ev_bl = frozen.geometry(EVAL_ROLE, args.cache)

    # c jets
    c_land, c_fit, c_ev, c_counts = charm_rows(args.h5_file, train_events, eval_events, test_events,
                                               rng, args.per_class_landmarks, args.per_class_fit,
                                               args.max_eval_c)
    print("c jets:", json.dumps(c_counts), flush=True)
    U_c_land, U_c_fit, U_c_ev = (encode_rows(frozen, r) for r in (c_land, c_fit, c_ev))

    X_land = np.vstack([X_bl[idx], U_c_land])
    y_land = np.concatenate([y_bl[idx], np.full(len(c_land), CHARM)])
    fit_sel = stratified_subset(y_fit_bl, min(2 * args.per_class_fit, len(y_fit_bl)), rng)
    X_fit = np.vstack([U_fit_bl[fit_sel], U_c_fit])
    y_fit = np.concatenate([y_fit_bl[fit_sel], np.full(len(c_fit), CHARM)])
    X_ev = np.vstack([U_ev_bl, U_c_ev])
    y_ev = np.concatenate([y_ev_bl, np.full(len(c_ev), CHARM)])
    rows_ev = np.concatenate([np.asarray(rows_ev_bl, np.int64), c_ev])
    print(f"landmarks {np.bincount(y_land)}, fit {np.bincount(y_fit)}, eval {np.bincount(y_ev)}",
          flush=True)

    # ---- spectral measurement and NPOR readout ----
    dim_rows, perf_rows, stages = [], [], {}
    for lam in args.lambdas:
        st = spectral_three_class(X_land, y_land, X_ev, args.k, lam, args.k_max, args.seed)
        stages[lam] = st
        pb, pc = st["proj"]["b"], st["proj"]["c"]
        k_b, k_c = max(1, int(round(pb["r"]))), max(1, int(round(pc["r"])))
        k_j = max(1, int(round(st["r_joint"])))
        dim_rows.append({
            "lambda_pi": lam, "r_b": pb["r"], "r_c": pc["r"], "r_joint": st["r_joint"],
            "effective_rank_of_coefficients": st["rank_2"], "cos_b_c_coefficients": st["cos_b_c"],
            "top3_b": " ".join(str(i + 1) for i in pb["order"][:3]),
            "top3_c": " ".join(str(i + 1) for i in pc["order"][:3]),
            "top3_joint": " ".join(str(i + 1) for i in st["joint_order"][:3]),
            "kappa_b_top2": float(pb["power"][pb["order"][:2]].sum() / pb["total"]),
            "kappa_c_top2": float(pc["power"][pc["order"][:2]].sum() / pc["total"]),
            "kappa_b_64": float(pb["power"].sum() / pb["total"]),
            "kappa_c_64": float(pc["power"].sum() / pc["total"])})
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in dim_rows[-1].items()}), flush=True)
        joint_cols = st["joint_order"][:k_j]
        for label, cb, cc in (("own_round_r", pb["order"][:k_b], pc["order"][:k_c]),
                              ("joint_round_r", joint_cols, joint_cols),
                              ("all64", np.arange(args.k_max), np.arange(args.k_max))):
            P = probs_from_log_ratios(formula(st, "b", cb), formula(st, "c", cc), st["priors"])
            perf_rows.append(metrics(f"npor_lambda{lam}_{label}", P, y_ev))
        perf_rows.append(metrics(f"npor_lambda{lam}_local_field", st["post_eval"], y_ev))
    pd.DataFrame(dim_rows).to_csv(out / "TABLE_dimension.csv", index=False)

    # ---- baselines on the same jets ----
    for k in (32, 128):
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(X_land, y_land)
        perf_rows.append(metrics(f"knn_landmarks_k{k}", knn.predict_proba(X_ev), y_ev))
    scaler = StandardScaler().fit(X_fit)
    logit = LogisticRegression(max_iter=5000).fit(scaler.transform(X_fit), y_fit)
    P_logit = logit.predict_proba(scaler.transform(X_ev))
    perf_rows.append(metrics("logistic_multinomial", P_logit, y_ev))
    for tagger, P in stored_scores(args.h5_file, rows_ev).items():
        perf_rows.append(metrics(tagger, P, y_ev))
    perf = pd.DataFrame(perf_rows)
    perf.to_csv(out / "TABLE_performance.csv", index=False)
    print(perf.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

    # ---- what the orbitals follow, with the logistic log-ratios as control ----
    truth = truth_table(truth_h5, rows_ev)
    lam_read = 0.0 if 0.0 in stages else args.lambdas[0]
    st = stages[lam_read]
    cols = list(dict.fromkeys(list(st["proj"]["b"]["order"][:2]) + list(st["proj"]["c"]["order"][:2])
                              + list(st["joint_order"][:3])))
    scores = {}
    for c in cols:
        sign = np.sign(st["proj"]["b"]["alpha"][c]) or 1.0
        scores[f"orbital{c + 1}"] = st["Phi_eval"][:, c] * sign
    scores["logistic_log_b_over_light"] = np.log(P_logit[:, BOTTOM] / P_logit[:, LIGHT])
    scores["logistic_log_c_over_light"] = np.log(P_logit[:, CHARM] / P_logit[:, LIGHT])
    corr_rows = []
    for jets, mask in (("b", y_ev == BOTTOM), ("c", y_ev == CHARM), ("light", y_ev == LIGHT),
                       ("all", np.ones(len(y_ev), bool))):
        for q in truth.columns:
            v = truth[q].to_numpy(float)[mask]
            ok = np.isfinite(v)
            if ok.sum() < 30 or np.nanstd(v[ok]) == 0:
                continue
            row = {"jets": jets, "quantity": q, "n": int(ok.sum())}
            for n, s in scores.items():
                row[n] = spearmanr(s[mask][ok], v[ok]).correlation
            corr_rows.append(row)
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(out / "TABLE_orbital_truth.csv", index=False)
    # mean orbital value per class: where each orbital places b, c and light
    place = pd.DataFrame([{"score": n, **{cls: float(np.median(s[y_ev == code]))
                                          for cls, code in (("light", LIGHT), ("b", BOTTOM), ("c", CHARM))}}
                          for n, s in scores.items()])
    place.to_csv(out / "TABLE_class_medians.csv", index=False)

    meta = {"counts": c_counts, "landmarks": np.bincount(y_land).tolist(),
            "fit": np.bincount(y_fit).tolist(), "eval": np.bincount(y_ev).tolist(),
            "lambdas": args.lambdas, "interpreted_lambda": lam_read,
            "orbitals_interpreted": [int(c) + 1 for c in cols],
            "seconds": round(time.time() - start, 1)}
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
