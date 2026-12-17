"""Rebuild the NPOR spectral stage on any set of labelled landmarks.

Used by experiments 10-12, which need the stage on other geometries, with
fewer landmarks, or with a modified potential. The steps and settings are
those of the repository (por_core), as in exp08.run_config; nothing is
re-implemented except the bookkeeping.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import roc_auc_score


def spectral_stage(X_land, y_land, X_eval, k=32, lam=0.1, k_max=64, seed=0,
                   shuffle_potential=False, scale_neighbor=None):
    """Graph, class field, potential, operator, orbitals and extension.

    shuffle_potential: permute V over the landmarks (same values, no spatial
    structure). New points then get the mean of V, since a shuffled potential
    has no value away from the landmarks.
    """
    from por_core.graph import build_self_tuning_graph, query_affinities_sparse
    from por_core.information import (class_priors, leave_one_out_kernel_posterior,
                                      posterior_from_affinities,
                                      predictive_information_potential)
    from por_core.operator import solve_por_eigensystem
    from por_core.orbitals import extend_orbitals
    from por_core.predictive_field_dimension import prior_corrected_log_odds_field

    t0 = time.time()
    X_land = np.asarray(X_land, float)
    y_land = np.asarray(y_land, int)
    k = int(min(k, len(y_land) - 1))
    graph = build_self_tuning_graph(X_land, n_neighbors=k,
                                    scale_neighbor=scale_neighbor or max(2, k // 2))
    priors = class_priors(y_land)
    posterior = leave_one_out_kernel_posterior(graph.W, y_land, priors, lambda0=1.0)
    V = np.asarray(predictive_information_potential(posterior, priors).V, float)
    if shuffle_potential:
        V = np.random.default_rng(seed + 99).permutation(V)
    n_comp = int(min(k_max, len(y_land) - 2))
    eig = solve_por_eigensystem(graph.W, graph.degree, V, n_components=n_comp,
                                alpha=1.0, beta=lam, random_state=seed)
    phi = np.asarray(eig.phi, float)
    eigenvalues = np.asarray(eig.eigenvalues, float)

    D = np.asarray(graph.degree, float)
    field = prior_corrected_log_odds_field(posterior, priors)
    mean = float(np.sum(D * field) / D.sum())
    centred = field - mean
    norm = np.sqrt(np.sum(D[:, None] * phi * phi, axis=0))
    alpha = (phi.T @ (D * centred)) / norm
    power = alpha ** 2
    total = float(np.sum(D * centred ** 2))
    q = power / power.sum()
    r_pf = float(1.0 / np.sum(q ** 2))

    A, d = query_affinities_sparse(graph, np.asarray(X_eval, float))
    post_ev = posterior_from_affinities(A, y_land, priors, lambda0=1.0)
    V_ev = np.asarray(predictive_information_potential(post_ev, priors).V, float)
    if shuffle_potential:
        V_ev = np.full_like(V_ev, V.mean())
    Phi_ev, stable = extend_orbitals(A, d, phi, eigenvalues, V_ev, alpha=1.0, beta=lam,
                                     denominator_floor=1e-5)
    Phi_ev = np.asarray(Phi_ev, float)
    usable = len(eigenvalues) if np.all(stable) else int(np.argmin(stable))
    order = np.argsort(-power[:usable], kind="stable")
    return {
        "phi": phi, "eigenvalues": eigenvalues, "degree": D, "centred": centred,
        "mean": mean, "alpha": alpha, "power": power, "total": total, "r_PF": r_pf,
        "order": order, "usable": usable, "Phi_eval": Phi_ev,
        "local_field_eval": np.log(post_ev[:, 1]) - np.log(post_ev[:, 0]),
        "seconds": time.time() - t0,
    }


def formula_score(stage, columns):
    """Zero-parameter spectral formula on the given orbitals (D-norm fit)."""
    cols = np.sort(np.asarray(columns, int))
    root = np.sqrt(stage["degree"])
    coef, *_ = np.linalg.lstsq(stage["phi"][:, cols] * root[:, None],
                               stage["centred"] * root, rcond=None)
    return stage["Phi_eval"][:, cols] @ coef + stage["mean"]


def oriented_orbital(stage, index):
    """Orbital values on the evaluation points, signed so that b is high."""
    return stage["Phi_eval"][:, index] * np.sign(stage["alpha"][index])


def summary(stage, y_eval):
    """r_PF, the top orbitals and the AUCs used throughout the paper."""
    k_round = max(1, int(round(stage["r_PF"])))
    top = stage["order"][:k_round]
    out = {
        "r_PF": stage["r_PF"],
        "K_round": k_round,
        "top_orbitals": " ".join(str(int(c) + 1) for c in np.sort(top)),
        "kappa_top2": float(stage["power"][stage["order"][:2]].sum() / stage["total"]),
        "auc_top1": roc_auc_score(y_eval, oriented_orbital(stage, stage["order"][0])),
        "auc_formula_round": roc_auc_score(y_eval, formula_score(stage, top)),
        "auc_formula_all": roc_auc_score(y_eval, formula_score(stage, np.arange(stage["usable"]))),
        "auc_local_field": roc_auc_score(y_eval, stage["local_field_eval"]),
        "seconds": stage["seconds"],
    }
    return out
