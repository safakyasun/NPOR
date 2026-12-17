"""Readouts that can be fitted on the SAME frozen orbitals.

The published pipeline ties the score to the probability: P(b|x) = f(x)^T M_b
f(x) with f on the unit sphere.  A quadratic form on a sphere cannot be
monotonically recalibrated, so a negative-log-likelihood fit trades ranking in
the high-purity tail for calibration in the bulk.  Each readout below is a
different way of turning the same orbitals into a score, which is exactly the
paired-readout comparison the paper lists as missing.

`spectral_llr` fits nothing at all: it expands the landmark log-odds field in
the orbital basis, so its coefficients follow from the data by least squares.
"""

from __future__ import annotations

import itertools
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

EPS = 1e-12


def _logistic(Ftr, ytr, Fte, C=1.0):
    scaler = StandardScaler().fit(Ftr)
    model = LogisticRegression(max_iter=8000, C=C).fit(scaler.transform(Ftr), ytr)
    return model.predict_proba(scaler.transform(Fte))[:, 1], model


def quadratic_monomials(A):
    """The a_i a_j products.  a^T M a is LINEAR in these, so a logistic fit on
    them spans the same ranking family as the PSD readout, without forcing the
    probability to equal the quadratic form."""
    K = A.shape[1]
    return np.column_stack([
        A[:, i] * A[:, j]
        for i, j in itertools.combinations_with_replacement(range(K), 2)
    ])


def psd_published(model, Xte=None, state_te=None):
    """The published readout, re-evaluated: P(b|x) = f^T M_b f."""
    if state_te is None:
        raise ValueError("Pass the normalised selected state.")
    return model.measurement_.predict_proba(state_te)[:, 1]


def psd_refit(state_tr, y_tr, state_te, rank=None, rho=1e-3, l2=1e-4, seed=42):
    """Refit the same PSD family on a different split, for a like-for-like check."""
    from por_core.readout import StructuredOrbitalMeasurement
    m = StructuredOrbitalMeasurement(rank=rank, rho=rho, l2=l2, random_state=seed)
    m.fit(np.asarray(state_tr, float), np.asarray(y_tr, int))
    return m.predict_proba(np.asarray(state_te, float))[:, 1], m


def logistic_on_state(state_tr, y_tr, state_te):
    """Linear in the normalised state: keeps the sphere, drops the quadratic form."""
    return _logistic(state_tr, y_tr, state_te)[0]


def calibrated_quadratic(state_tr, y_tr, state_te):
    """Same ranking family as PSD, but score and probability are separated by a
    monotone link.  This isolates the cost of the training objective."""
    return _logistic(quadratic_monomials(state_tr), y_tr,
                     quadratic_monomials(state_te))[0]


def logistic_on_orbitals(Phi_tr, y_tr, Phi_te, selected):
    """Linear in the UNNORMALISED orbitals: also keeps the radial coordinate,
    which the sphere normalisation discards even though |r(x)| depends on the
    local predictive information through the extension denominator."""
    idx = np.asarray(selected, int)
    return _logistic(Phi_tr[:, idx], y_tr, Phi_te[:, idx])[0]


def spectral_llr(model, Phi_te, selected=None, tail_weight=0.0):
    """Zero fitted parameters.

        s_K(x) = sum_k c_k phi_k(x),
        c = argmin_c sum_i w_i ( h_i - sum_k c_k phi_k(x_i) )^2

    h is the prior-corrected log-odds field on the landmarks and w_i = D_ii.
    With that weight the orbitals are orthonormal in L2(D), so c_k are Fourier
    coefficients and the truncation error is exactly sum_{k>K} c_k^2.  By
    Parseval s_K is the closest function to h inside span{phi_1..phi_K}, which
    gives the selection rule an optimality statement that ceil(r_PF) lacks.

    tail_weight > 0 tilts the inner product towards large |h|, the region that
    sets high-purity working points; L2(D) weights the dense bulk instead.
    """
    from por_core.predictive_field_dimension import prior_corrected_log_odds_field

    core = model.core_
    idx = (np.asarray(model.selected_orbital_indices_, int)
           if selected is None else np.asarray(selected, int))
    phi = np.asarray(core.eigensystem.phi, float)[:, idx]
    degree = np.asarray(core.base.graph.degree, float)
    field = prior_corrected_log_odds_field(core.base.posterior, core.base.priors)

    w = degree.copy()
    if tail_weight > 0:
        centred = np.abs(field - np.average(field, weights=w))
        centred = centred / max(np.std(centred), EPS)
        w = w * np.exp(np.clip(tail_weight * centred, 0.0, 6.0))
    mean = float(np.sum((w / w.sum()) * field))
    coef, *_ = np.linalg.lstsq(phi * np.sqrt(w)[:, None],
                               (field - mean) * np.sqrt(w), rcond=None)
    residual = float(
        np.sum(w * (field - (phi @ coef + mean)) ** 2)
        / max(np.sum(w * (field - mean) ** 2), EPS)
    )
    score = np.asarray(Phi_te, float)[:, idx] @ coef + mean
    return score, {"coefficients": coef.tolist(), "mean": mean,
                   "truncation_residual": residual, "n_fitted_parameters": 0}


def truncation_residual_curve(model, k_max=None, tail_weight=0.0):
    """Residual fraction of the log-odds field left unexplained by K orbitals.

    This is the quantity to put a tolerance on:
        K* = min{ K : residual(K) <= delta }
    It replaces ceil(r_PF), which is discontinuous and carries no guarantee.
    """
    from por_core.predictive_field_dimension import prior_corrected_log_odds_field

    core = model.core_
    phi_all = np.asarray(core.eigensystem.phi, float)
    degree = np.asarray(core.base.graph.degree, float)
    field = prior_corrected_log_odds_field(core.base.posterior, core.base.priors)
    limit = phi_all.shape[1] if k_max is None else min(int(k_max), phi_all.shape[1])

    w = degree.copy()
    if tail_weight > 0:
        centred = np.abs(field - np.average(field, weights=w))
        centred = centred / max(np.std(centred), EPS)
        w = w * np.exp(np.clip(tail_weight * centred, 0.0, 6.0))
    mean = float(np.sum((w / w.sum()) * field))
    target = (field - mean) * np.sqrt(w)
    denominator = max(float(np.sum(w * (field - mean) ** 2)), EPS)

    rows = []
    for K in range(1, limit + 1):
        phi = phi_all[:, :K]
        coef, *_ = np.linalg.lstsq(phi * np.sqrt(w)[:, None], target, rcond=None)
        pred = phi @ coef + mean
        rows.append({
            "K": K,
            "truncation_residual": float(np.sum(w * (field - pred) ** 2) / denominator),
            "eigenvalue": float(core.eigensystem.eigenvalues[K - 1]),
        })
    return rows
