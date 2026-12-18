"""Empirical-Bernstein confidence sequences for a running average.

Implements the construction of Choe & Ramdas (2024, Operations Research,
Theorem 2), which rests on Howard, Ramdas, McAuliffe & Sekhon (2021, Annals of
Statistics): for observations x_i in [-c/2, c/2] revealed in order, the
interval

    mean(x_1..x_t) +/- u(V_t) / t,   V_t = sum (x_i - g_i)^2,

covers Delta_t = (1/t) sum E[x_i | past] simultaneously for all t with
probability at least 1 - alpha, where g_i is any prediction of x_i made from
x_1..x_{i-1} and u is a sub-exponential uniform boundary with scale c and
crossing probability alpha/2 per side.

The boundary used here is the polynomial stitched boundary of Howard et al.
(2021), Theorem 1 (arXiv:1810.08240): with h(k) = (k+1)^s zeta(s),
l(v) = s log log(eta v / m) + log(zeta(s) / (alpha log^s eta)),
k1 = (eta^(1/4) + eta^(-1/4)) / sqrt(2), k2 = (sqrt(eta) + 1) / 2,

    S_alpha(v) = sqrt(k1^2 v l(v) + k2^2 c^2 l(v)^2) + k2 c l(v),   u(v) = S_alpha(max(v, m)).

Checked on 14 Nov 2026 against a machine-read copy of the paper, and on 22 Nov
2026 against arXiv:1810.08240v9 (Theorem 1, eq. 8, and its proof in Appendix
A.1) and numerically against the first author's package `confseq` 0.0.11
(poly_stitching_bound; largest relative difference 1e-14).  The paper's eq. (10)
prints a smaller form, k1 sqrt(v l) + c k2 l, which its proof does not cover.  See
planning/VERIFICATION_INFERENCE_FORMULAS_2026-11-22.md.  The first
version of this file, written from memory, used k1 sqrt(v l) + c k2 l, which
is SMALLER than the theorem's boundary and therefore not justified; results
produced with it are superseded.  The paper applies this sub-gamma
boundary to the empirical-Bernstein case with c = b - a (its eq. 24).
"""
from __future__ import annotations

import numpy as np


def _zeta(s: float, n: int = 100_000) -> float:
    """Riemann zeta for s > 1 by direct sum plus an integral tail correction."""
    k = np.arange(1, n + 1, dtype=float)
    return float(np.sum(k ** -s) + n ** (1.0 - s) / (s - 1.0) - 0.5 * n ** -s)


def stitched_boundary(v, alpha: float, c: float, m: float,
                      eta: float = 2.0, s: float = 1.4):
    """One-sided stitched uniform boundary for a sub-gamma process.

    v      intrinsic time (variance process); values below m are treated as m
    alpha  crossing probability for this one side
    c      scale (for bounded observations, the width of their range)
    m      intrinsic time at which the boundary starts; fixed in advance
    """
    v = np.maximum(np.asarray(v, dtype=float), m)
    ell = s * np.log(np.log(eta * v / m)) + np.log(_zeta(s) / (alpha * np.log(eta) ** s))
    k1 = (eta ** 0.25 + eta ** -0.25) / np.sqrt(2.0)
    k2 = (np.sqrt(eta) + 1.0) / 2.0
    # Howard et al. (2021), Theorem 1, eq. (8):
    #   S_alpha(v) = sqrt(k1^2 v l(v) + k2^2 c^2 l(v)^2) + k2 c l(v)
    return np.sqrt(k1 ** 2 * v * ell + (k2 * c * ell) ** 2) + k2 * c * ell


def eb_confidence_sequence(x, c: float, alpha: float, m: float):
    """Two-sided empirical-Bernstein confidence sequence for the running mean.

    x      observations in order of revelation, each in [-c/2, c/2]
    Returns (running_mean, lower, upper) as arrays of len(x).
    """
    x = np.asarray(x, dtype=float)
    if np.any(np.abs(x) > c / 2 + 1e-12):
        raise ValueError("observation outside [-c/2, c/2]")
    t = np.arange(1, len(x) + 1)
    mean = np.cumsum(x) / t
    pred = np.concatenate([[0.0], mean[:-1]])       # prediction of x_i from the past
    v = np.cumsum((x - pred) ** 2)
    half = stitched_boundary(v, alpha / 2.0, c, m) / t
    return mean, mean - half, mean + half


def asymptotic_confidence_sequence(x, alpha: float, t_star: int = 90):
    """Asymptotic confidence sequence for the running mean (two-sided).

    Robbins normal-mixture form used by Waudby-Smith et al. ("Time-uniform
    central limit theory and asymptotic confidence sequences"):

        mean_t +/- sd_t * sqrt( 2 (t rho^2 + 1) / (t^2 rho^2) * log( sqrt(t rho^2 + 1) / alpha ) )

    with rho chosen to make the sequence tightest near t_star.  Needs no bound
    on the observations but holds only asymptotically.  The half-width matches Theorem 2.2 of the paper
    (arXiv:2103.06476), checked on 14 Nov 2026; alpha is two-sided.  Theorem 2.2
    is for i.i.d. data.  For martingale dependence with time-varying means the
    paper's Proposition 2.5 needs a Lindeberg-type condition and a consistent
    estimator of the average conditional variance; the plain sample variance
    used here has not been shown to satisfy that for these data.  The choice of
    rho below was not checked against the paper's appendix; any fixed rho is
    admissible.
    """
    x = np.asarray(x, dtype=float)
    t = np.arange(1, len(x) + 1)
    mean = np.cumsum(x) / t
    var = np.maximum(np.cumsum(x ** 2) / t - mean ** 2, 1e-12)
    la = -2.0 * np.log(alpha)
    rho2 = (la + np.log(la + 1.0)) / t_star
    half = np.sqrt(var) * np.sqrt(2.0 * (t * rho2 + 1.0) / (t ** 2 * rho2)
                                  * np.log(np.sqrt(t * rho2 + 1.0) / alpha))
    return mean, mean - half, mean + half


# --- e-processes and e-BH -----------------------------------------------------

# Fixed in advance and not tuned on data: fractions of the admissible range
# [0, 1/c) at which the exponential e-process is evaluated, mixed with equal
# weights.  Any distribution on [0, 1/c) gives a valid e-process.
LAMBDA_FRACTIONS = (0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.4, 0.6, 0.8)


def _psi_e(lam, c):
    """psi_{E,c}(lambda) = (-log(1 - c lambda) - c lambda) / c^2, for 0 <= lambda < 1/c."""
    return (-np.log1p(-c * lam) - c * lam) / c ** 2


def eprocess_improvement(x, c: float, fractions=LAMBDA_FRACTIONS):
    """Mixture e-process against the weak null "the running average of conditional
    means of x has been <= 0 at every time so far".

    Choe & Ramdas (2024), Theorem 3: for x_i in [-c/2, c/2] and any lambda in
    [0, 1/c),  exp(lambda * sum x_i - psi_{E,c}(lambda) * V_t)  is an e-process
    under that null, with V_t = sum (x_i - g_i)^2 and g_i predicted from the
    past; any mixture over lambda is again an e-process.  Large values are
    evidence that x has been positive on average.  Rejecting when the value
    reaches 1/alpha has error at most alpha at any stopping time.

    Returns the e-process as an array of len(x).
    """
    x = np.asarray(x, dtype=float)
    if np.any(np.abs(x) > c / 2 + 1e-12):
        raise ValueError("observation outside [-c/2, c/2]")
    t = np.arange(1, len(x) + 1)
    mean = np.cumsum(x) / t
    pred = np.concatenate([[0.0], mean[:-1]])
    s = np.cumsum(x)
    v = np.cumsum((x - pred) ** 2)
    lams = np.asarray(fractions, dtype=float) / c
    logs = lams[:, None] * s[None, :] - _psi_e(lams, c)[:, None] * v[None, :]
    mx = logs.max(axis=0)
    return np.exp(mx) * np.mean(np.exp(logs - mx), axis=0)


def e_bh(e_values, alpha: float):
    """e-BH (Wang & Ramdas 2022): boolean array of rejected hypotheses.

    Rejects the k* hypotheses with the largest e-values, where k* is the
    largest k such that the k-th largest e-value is at least K / (alpha k).
    Controls the false discovery rate at alpha under arbitrary dependence.
    """
    e = np.asarray(e_values, dtype=float)
    K = len(e)
    order = np.argsort(-e)
    ok = e[order] >= K / (alpha * np.arange(1, K + 1))
    k_star = int(np.max(np.where(ok)[0]) + 1) if ok.any() else 0
    out = np.zeros(K, dtype=bool)
    out[order[:k_star]] = True
    return out
