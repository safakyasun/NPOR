#!/usr/bin/env python3
"""
Experiment 5 - is the number of orbitals chosen by the rule the right one?

exp02 could only scan K <= 3, because the model's own transform returns the
selected prefix.  Here every computed mode is extended to the jets, so the
scan covers the whole orbital bank (64 modes in the paper configuration).

Three things are measured:

1. The landmark field spectrum: projection alpha_k of the prior-corrected
   log-odds field on each orbital, the within-bank weights q_k used by the
   rule, and the ABSOLUTE captured fraction kappa_K, which by Parseval
   (orbitals orthonormal in L2(D)) needs no modes beyond those computed.

2. Performance on a development split for every K, in two orders:
     eigen : lowest-energy prefix, the order the rule uses
     field : orbitals sorted by field power alpha_k^2 (no jet labels used)
   with two readouts:
     formula  : s(x) = mean + sum_k c_k phi_k(x), c fitted on the LANDMARK
                field only (zero parameters fitted on jets)
     logistic : logistic regression on the raw orbitals, fitted on --fit-role

3. An optimum K defined without reference to the rule: the smallest K whose
   AUC is within one paired-bootstrap standard error of the best K (the
   one-standard-error rule), with the bootstrap resampling EVENTS.  This is
   compared with the K selected by the rule.

When geometry_<role>.npz is already in the cache (exp03 writes it), no HDF5
pass is needed.  Development roles only; the locked test is refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from npor_journal.orbital_io import FrozenNPOR, TEST_ROLE
from npor_journal import wp


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--fit-role", default="derivative_gate")
    p.add_argument("--eval-role", default="wp_validation")
    p.add_argument("--bootstrap", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp05_dimension_optimum")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# fast weighted AUC for an event bootstrap
# ---------------------------------------------------------------------------

class WeightedAUC:
    """AUC of one score under many jet-weight vectors.

    The sort order of a score does not depend on the weights, so it is
    computed once; each bootstrap replicate is then a cumulative sum.
    Ties count one half, as in the Mann-Whitney statistic.
    """

    def __init__(self, score, y):
        score = np.asarray(score, float)
        self.y = np.asarray(y, int)
        self.order = np.argsort(score, kind="mergesort")
        sorted_score = score[self.order]
        # group id of equal scores, in sorted order
        self.group = np.concatenate(
            ([0], np.cumsum(np.diff(sorted_score) != 0)))
        self.n_groups = int(self.group[-1]) + 1
        self.pos_sorted = self.y[self.order] == 1

    def __call__(self, weights):
        w = np.asarray(weights, float)[self.order]
        w_pos = np.where(self.pos_sorted, w, 0.0)
        w_neg = np.where(self.pos_sorted, 0.0, w)
        g_neg = np.bincount(self.group, weights=w_neg, minlength=self.n_groups)
        g_pos = np.bincount(self.group, weights=w_pos, minlength=self.n_groups)
        below = np.cumsum(g_neg) - g_neg          # negatives strictly below
        numerator = np.sum(g_pos * (below + 0.5 * g_neg))
        denominator = g_pos.sum() * g_neg.sum()
        return numerator / denominator if denominator > 0 else np.nan


def event_weights(event_number, n_boot, seed):
    """Jet weights for n_boot event-level bootstrap replicates."""
    _, inverse = np.unique(np.asarray(event_number), return_inverse=True)
    n_events = int(inverse.max()) + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = rng.multinomial(n_events, np.full(n_events, 1.0 / n_events))
        yield counts[inverse].astype(float)


# ---------------------------------------------------------------------------
# landmark field spectrum
# ---------------------------------------------------------------------------

def field_spectrum(model):
    from por_core.predictive_field_dimension import prior_corrected_log_odds_field

    core = model.core_
    phi = np.asarray(core.eigensystem.phi, float)
    eig = np.asarray(core.eigensystem.eigenvalues, float)
    degree = np.asarray(core.base.graph.degree, float)
    field = prior_corrected_log_odds_field(core.base.posterior, core.base.priors)
    mean = float(np.sum(degree * field) / np.sum(degree))
    centred = field - mean
    norm = np.sqrt(np.maximum(np.sum(degree[:, None] * phi * phi, axis=0), 1e-300))
    alpha = (phi.T @ (degree * centred)) / norm
    power = alpha ** 2
    total = float(np.sum(degree * centred ** 2))
    frame = pd.DataFrame({
        "orbital": np.arange(1, len(eig) + 1),
        "eigenvalue": eig,
        "alpha": alpha,
        "power": power,
        "q_within_bank": power / power.sum(),
        "cumulative_within_bank": np.cumsum(power) / power.sum(),
        "kappa_absolute": np.cumsum(power) / total,
        "orbital_norm_D": norm,
    })
    frame["rank_by_power"] = frame["power"].rank(ascending=False,
                                                method="first").astype(int)
    return frame, dict(phi=phi, degree=degree, centred=centred, mean=mean,
                       total=total)


def formula_coefficients(landmark, columns):
    """Least-squares fit of the landmark field in L2(D) on the given orbitals."""
    phi = landmark["phi"][:, columns]
    root = np.sqrt(landmark["degree"])
    coef, *_ = np.linalg.lstsq(phi * root[:, None], landmark["centred"] * root,
                               rcond=None)
    fitted = phi @ coef
    residual = float(np.sum(landmark["degree"] * (landmark["centred"] - fitted) ** 2)
                     / landmark["total"])
    return coef, residual


def logistic_scores(Phi_fit, y_fit, Phi_ev):
    scaler = StandardScaler().fit(Phi_fit)
    model = LogisticRegression(max_iter=5000).fit(scaler.transform(Phi_fit), y_fit)
    return model.predict_proba(scaler.transform(Phi_ev))[:, 1]


# ---------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    if TEST_ROLE in (args.fit_role, args.eval_role):
        raise SystemExit("exp05 is a development experiment; the locked test "
                         "is not used here.")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    model = frozen.model
    from por_core.working_point_scan import extend_frozen_orbitals

    U_fit, y_fit, ev_fit, _ = frozen.geometry(args.fit_role, args.cache)
    U_ev, y_ev, ev_ev, _ = frozen.geometry(args.eval_role, args.cache)
    if np.intersect1d(ev_fit, ev_ev).size:
        raise RuntimeError("Fit and evaluation roles share events.")

    bank = int(np.asarray(model.core_.eigensystem.phi).shape[1])
    Phi_fit, stable_fit = extend_frozen_orbitals(model, U_fit, bank)
    Phi_ev, stable_ev = extend_frozen_orbitals(model, U_ev, bank)
    stable = int(min(stable_fit, stable_ev))
    print(f"orbital bank {bank}, stable prefix {stable}, "
          f"fit {len(y_fit)} jets, eval {len(y_ev)} jets", flush=True)

    # the extension must reproduce what the model itself returns
    selected = np.asarray(model.selected_orbital_indices_, int)
    reference = np.asarray(model._extend_in_chunks(model.core_, U_ev[:2000],
                                                   model.required_orbital_bank_))
    check = float(np.max(np.abs(reference[:, :reference.shape[1]]
                                - Phi_ev[:2000, :reference.shape[1]])))
    print(f"max |difference| to the model's own extension: {check:.2e}")

    spectrum, landmark = field_spectrum(model)
    spectrum.to_csv(out / "field_spectrum.csv", index=False)

    usable = np.arange(stable)
    orders = {
        "eigen": usable,
        "field": usable[np.argsort(-spectrum["power"].to_numpy()[usable],
                                   kind="stable")],
    }

    rows, auc_objects = [], {}
    for order_name, order in orders.items():
        for K in range(1, stable + 1):
            cols = np.sort(order[:K])
            coef, residual = formula_coefficients(landmark, cols)
            scores = {
                "formula": Phi_ev[:, cols] @ coef + landmark["mean"],
                "logistic": logistic_scores(Phi_fit[:, cols], y_fit,
                                            Phi_ev[:, cols]),
            }
            part = wp.table(y_ev, scores)
            for _, row in part.iterrows():
                record = {"order": order_name, "K": K,
                          "orbitals_one_based": " ".join(str(c + 1) for c in cols),
                          "landmark_residual": residual,
                          "kappa_of_set": 1.0 - residual}
                record.update(row.to_dict())
                rows.append(record)
                auc_objects[(order_name, row["method"], K)] = WeightedAUC(
                    scores[row["method"]], y_ev)
        print(f"  order={order_name} done ({time.time() - start:.0f}s)", flush=True)

    scan = pd.DataFrame(rows)

    # paired event bootstrap of AUC for every (order, readout, K)
    keys = list(auc_objects)
    draws = np.empty((args.bootstrap, len(keys)))
    for b, weights in enumerate(event_weights(ev_ev, args.bootstrap, args.seed)):
        for j, key in enumerate(keys):
            draws[b, j] = auc_objects[key](weights)
    column = {key: j for j, key in enumerate(keys)}

    summary = {
        "rule_selected_K": int(len(selected)),
        "rule_selected_orbitals_one_based": (selected + 1).tolist(),
        "orbital_bank": bank,
        "stable_prefix": stable,
        "extension_check_max_abs_difference": check,
        "landmark_field": {
            "bank_captures_fraction_of_total_field":
                float(spectrum["kappa_absolute"].iloc[-1]),
            "K_at_kappa_absolute": {
                str(t): (int(spectrum.index[spectrum["kappa_absolute"] >= t][0] + 1)
                         if (spectrum["kappa_absolute"] >= t).any() else None)
                for t in (0.90, 0.95, 0.97)},
            "field_order_top10_one_based":
                (orders["field"][:10] + 1).tolist(),
        },
        "bootstrap_replicates": int(args.bootstrap),
        "optimum": {},
    }
    scan["auc_se_bootstrap"] = np.nan
    scan["delta_auc_to_best"] = np.nan
    scan["delta_auc_to_best_se"] = np.nan
    for order_name in orders:
        for method in ("formula", "logistic"):
            mask = (scan["order"] == order_name) & (scan["method"] == method)
            sub = scan[mask]
            best_K = int(sub.loc[sub["auc"].idxmax(), "K"])
            best = draws[:, column[(order_name, method, best_K)]]
            one_se, ci95 = None, None
            for idx, row in sub.sort_values("K").iterrows():
                K = int(row["K"])
                this = draws[:, column[(order_name, method, K)]]
                diff = best - this
                se = float(np.nanstd(diff))
                scan.loc[idx, "auc_se_bootstrap"] = float(np.nanstd(this))
                scan.loc[idx, "delta_auc_to_best"] = float(
                    sub.loc[sub["K"] == best_K, "auc"].iloc[0] - row["auc"])
                scan.loc[idx, "delta_auc_to_best_se"] = se
                if one_se is None and scan.loc[idx, "delta_auc_to_best"] <= se:
                    one_se = K
                if ci95 is None and np.nanpercentile(diff, 2.5) <= 0.0:
                    ci95 = K
            summary["optimum"][f"{order_name}/{method}"] = {
                "best_K_by_auc": best_K,
                "best_auc": float(sub["auc"].max()),
                "K_opt_one_standard_error": one_se,
                "K_opt_95pct_interval_contains_best": ci95,
            }

    scan.to_csv(out / "TABLE_scan_all_K.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2),
                                      encoding="utf-8")

    show = scan[(scan["K"] <= 8) | (scan["K"].isin([12, 16, 24, 32, 48, 64]))]
    show = show[["order", "method", "K", "orbitals_one_based", "kappa_of_set",
                 "auc", "delta_auc_to_best", "delta_auc_to_best_se",
                 "R60", "R70", "R77", "R85"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps(summary, indent=2))
    print(f"written to {out}  ({time.time() - start:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
