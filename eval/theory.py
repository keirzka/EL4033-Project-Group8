"""Closed-form helpers for the FAR/delay trade-off and the minimum detectable fault size (docs: report Analysis).

All in sigma units for a scalar whitened residual. ARL formulas are Siegmund approximations for i.i.d. Gaussian
data (verify against a CUSUM textbook before quoting in the report); real innovations are only approximately white.
"""
from math import comb, erfc, exp, sqrt
from scipy.stats import norm


def Q(x):
    return 0.5 * erfc(x / sqrt(2.0))


def p_fa(tau):
    return Q(tau)


def p_detect(tau, mu):
    return Q(tau - mu)


def p_confirm(p, M, N):
    """Probability that an M-of-N filter fires when each step is raw-alarm with probability p (independent steps)."""
    return sum(comb(N, k) * p**k * (1 - p) ** (N - k) for k in range(M, N + 1))


def arl_cusum(k, h, delta=0.0):
    """One-sided CUSUM average run length (steps). k = reference value, h = threshold, delta = mean shift (all in sigma)."""
    b = h + 1.166
    D = delta - k
    if abs(D) < 1e-9:
        return b * b
    return (exp(-2 * D * b) + 2 * D * b - 1) / (2 * D * D)


def far_per_min_from_arl0(arl0, rate_hz=100.0):
    return 60.0 * rate_hz / arl0


def delay_ms_from_arl1(arl1, rate_hz=100.0):
    return 1000.0 * arl1 / rate_hz


def cusum_tradeoff(mu, k, hs, rate_hz=100.0):
    """(FAR per minute, expected delay in ms) for each threshold h."""
    return [(far_per_min_from_arl0(arl_cusum(k, h, 0.0), rate_hz), delay_ms_from_arl1(arl_cusum(k, h, mu), rate_hz)) for h in hs]


def min_detectable_delta(d_bar, sigma, g, alpha, beta):
    """Scalar static-threshold bound: delta_min > (d_bar + (z_alpha + z_beta) sigma) / |g|, with per-step alpha, beta."""
    z_a, z_b = norm.isf(alpha), norm.isf(beta)
    return (d_bar + (z_a + z_b) * sigma) / abs(g)
