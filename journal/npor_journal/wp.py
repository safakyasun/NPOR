"""Working-point table in the paper's own metric definition."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EFFICIENCIES = (0.60, 0.70, 0.77, 0.85)


def table(y, scores: dict, efficiencies=EFFICIENCIES):
    """One row per method, using the repository's own rejection estimator so
    the numbers are directly comparable with Table 1 of the paper."""
    from por_hep.flavour_metrics import background_rejection_at_signal_efficiency

    y = np.asarray(y, int)
    rows = []
    for name, score in scores.items():
        score = np.asarray(score, float)
        row = {"method": name, "auc": float(roc_auc_score(y, score))}
        for eff in efficiencies:
            result = background_rejection_at_signal_efficiency(y, score, eff)
            label = f"R{int(round(eff * 100))}"
            row[label] = float(result["light_rejection"])
            row[f"{label}_lo68"] = float(result["light_rejection_lower_68"])
            row[f"{label}_hi68"] = float(result["light_rejection_upper_68"])
            row[f"{label}_light_mistags"] = int(result["light_mistagged_jets"])
            row[f"{label}_achieved_eps_b"] = float(result["achieved_b_efficiency"])
            row[f"{label}_censored"] = bool(
                result["zero_observed_light_mistags_censored"])
        rows.append(row)
    return pd.DataFrame(rows)


def paired_bootstrap(y, a, b, event_number=None, n=2000, seed=0):
    """Paired difference in AUC, resampled over EVENTS when they are given, so
    jets from the same event stay together."""
    y = np.asarray(y, int); a = np.asarray(a, float); b = np.asarray(b, float)
    rng = np.random.default_rng(seed)
    if event_number is None:
        groups = [np.array([i]) for i in range(len(y))]
    else:
        event_number = np.asarray(event_number)
        order = np.argsort(event_number, kind="stable")
        groups = np.split(order, np.flatnonzero(
            np.diff(event_number[order]) != 0) + 1)
    draws = np.empty(n)
    for t in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        if len(np.unique(y[idx])) < 2:
            draws[t] = np.nan
            continue
        draws[t] = roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])
    draws = draws[np.isfinite(draws)]
    return {
        "delta_auc": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
        "ci68": [float(np.percentile(draws, 16)), float(np.percentile(draws, 84))],
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "p_positive": float(np.mean(draws > 0)),
        "n_replicates": int(len(draws)),
    }
