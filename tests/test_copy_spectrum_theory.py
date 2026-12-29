"""Numerical checks of the statements proved in docs/article/tmlr_theory_appendix_2026-12-29.md."""
import itertools
from math import comb

import numpy as np

MOMENTS = [1, 0, .3, .1, .4, .2, .9]                 # of the noise; not Gaussian


def rewrite_matrix(a, u, n):
    """Column j: coefficients of E (a y + u + e)^j in 1, y, ..., y^n."""
    M = np.zeros((n + 1, n + 1))
    for j in range(n + 1):
        for k in range(j + 1):
            M[k, j] = comb(j, k) * a ** k * sum(comb(j - k, i) * u ** (j - k - i) * MOMENTS[i] for i in range(j - k + 1))
    return M


def test_spectrum_and_stationary_moments():
    for a, p in itertools.product((-.6, 0., .3, .8), (0., .4, .9)):
        Q = rewrite_matrix(a, .7, 6)
        P = p * np.eye(7) + (1 - p) * Q
        assert np.allclose(np.sort(np.linalg.eigvals(P).real), np.sort([p + (1 - p) * a ** n for n in range(7)]), atol=1e-6)
        w, v = np.linalg.eig(Q.T)
        m = v[:, np.argmax(w.real)].real
        assert np.allclose((m / m[0]) @ P, m / m[0])  # stationary moments of the rewrite chain are stationary under P


def test_slower_only_for_nonnegative_a():
    p = np.linspace(.01, .99, 99)
    for a, n in itertools.product((0., .2, .9), (1, 2, 3)):
        assert (p + (1 - p) * a ** n > a ** n).all() and (n == 1 or (p + (1 - p) * a ** n > (p + (1 - p) * a) ** n).all())
    assert abs(.3 + .7 * -.5) < .5                   # a negative mode can become faster


def test_two_lag_dominant_root_moves_toward_one():
    rng, used = np.random.default_rng(0), 0
    for a1, a2 in rng.uniform(-1, 1, (3000, 2)):
        root = lambda p: np.roots([1, -(p + (1 - p) * a1), -(1 - p) * a2])
        z = root(0.)
        if np.abs(z).max() >= 1 or np.abs(z.imag).max() > 0 or z.real.max() <= 1e-6:
            continue
        used += 1
        r = root(.5)
        assert np.abs(r.imag).max() < 1e-12 and z.real.max() < r.real.max() < 1 and np.abs(r).max() < 1
    assert used > 300


def test_selection_and_planning_bounds():
    rng = np.random.default_rng(1)
    for _ in range(300):
        p, q, dp, dq = rng.random((4, 9))
        h, est = (1 - p) * q, (1 - dp) * dq
        assert h.max() - h[est.argmax()] <= 2 * (np.abs(p - dp) + np.abs(q - dq)).max() + 1e-12
        S, A, H = 5, 3, 4                             # random finite chain: success h, otherwise move by T
        h, T = rng.random((S, A)) * rng.random(), rng.dirichlet(np.ones(S), (S, A))
        g, best, greedy = h.argmax(1), np.zeros(S), np.zeros(S)
        for _ in range(H):
            best = (h + (1 - h) * (T @ best)).max(1)
            greedy = (h + (1 - h) * (T @ greedy))[np.arange(S), g]
        top = h.max(1); M, m = top.max(), top.min()
        bound = (1 - top) * ((1 - m) ** (H - 1) - (1 - M) ** (H - 1))
        assert (best - greedy <= bound + 1e-12).all() and (bound <= (1 - top) * (H - 1) * (M - m) + 1e-12).all()
