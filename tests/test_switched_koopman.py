"""The copy-mode Koopman operator and the enumeration on it."""
import itertools

import numpy as np
import pytest

from koopman_ae.command_mpc import model_from_dict, select_command
from koopman_ae.switched_koopman import (SwitchedKoopman, affine_sequence_costs, first_of_best, fit_switched,
                                         hit_probabilities)

CAND = np.array([0.6, 0.8, 1.0, 1.2, 1.4])


def model(weights=(4.0, -3.0, 0.0, 1.0, 0.0, 0.0), intercept=-1.0, sd=0.1):
    e = np.sort(np.random.default_rng(0).normal(0, sd, 400))
    return SwitchedKoopman(np.array([0.3, 0.1]), 0.6, 0.0, e, np.array(weights), intercept)


def test_fit_recovers_both_modes():
    rng, true, rows = np.random.default_rng(1), model(), []
    for _ in range(3000):
        y = y0 = float(rng.uniform(0.3, 1.8))
        c0, mode = 1.0, False
        for t in range(4):
            c = float(rng.choice(CAND))
            copied = bool(rng.random() < true.p_copy(c, c0, y, mode, t == 0))
            new = y if copied else float(true.rewrite_mean(y, y0, c) + rng.normal(0, 0.1))
            rows.append(dict(group="g", y=y, y_prev=y0, c=c, c_prev=c0, mode=mode, first=t == 0, copied=copied, y_next=new))
            y, y0, c0, mode = new, y, c, copied
    fit = fit_switched(rows)["g"]
    assert np.allclose([*fit.K, fit.B, fit.b], [0.3, 0.1, 0.6, 0.0], atol=0.02)
    for args in [(1.0, 1.0, 0.7, True, False), (1.0, 1.2, 0.7, False, False), (0.6, 1.4, 0.7, False, False)]:
        assert fit.p_copy(*args) == pytest.approx(float(true.p_copy(*args)), abs=0.04)


def test_enumeration_matches_a_direct_simulation():
    m, rng = model(), np.random.default_rng(2)
    table = hit_probabilities(m, (0.6, 0.7), 1.0, False, False, CAND, 0.95, 1.05, 3, np.random.default_rng(3), 4000)
    assert table.shape == (5, 5, 5)
    for seq in [(2, 2, 2), (3, 2, 3), (0, 4, 2)]:
        n = 40000
        y, y0, c0 = np.full(n, 0.6), np.full(n, 0.7), 1.0
        mode, hit = np.zeros(n, bool), np.zeros(n, bool)
        for k in seq:
            copied = rng.random(n) < m.p_copy(CAND[k], c0, y, mode, False)
            new = np.where(copied, y, m.rewrite_mean(y, y0, CAND[k]) + rng.choice(m.residuals, n))
            hit |= ~copied & (new >= 0.95) & (new <= 1.05)
            y, y0, c0, mode = new, y, CAND[k], copied
        assert table[seq] == pytest.approx(hit.mean(), abs=0.03)


def test_one_step_is_exact_and_needs_no_randomness():
    m = model()
    table = hit_probabilities(m, (0.6, 0.7), 1.0, False, False, CAND, 0.9, 1.1, 1, None)
    for c, v in zip(CAND, table):
        x = m.rewrite_mean(0.6, 0.7, c) + m.residuals
        assert v == pytest.approx((1 - m.p_copy(c, 1.0, 0.6, False, False)) * np.mean((x >= 0.9) & (x <= 1.1)))


def test_a_stuck_command_is_abandoned():
    strong = model(weights=(8.0, 0.0, 0.0, 0.0, 0.0, 0.0), intercept=-4.0, sd=0.2)
    v = hit_probabilities(strong, (0.5, 0.5), 1.4, True, False, CAND, 0.8, 1.2, 2, np.random.default_rng(0))
    assert first_of_best(v, CAND, 1.0)[0] != 4
    free = model(weights=(0.0,) * 6, intercept=-9.0, sd=0.2)
    one = hit_probabilities(free, (0.5, 0.5), 1.4, True, False, CAND, 0.8, 1.2, 1, None)
    assert first_of_best(one, CAND, 1.0)[0] == 4


def test_affine_enumeration_matches_brute_force_and_the_held_controller():
    d = {"K": [[0.5, 0.2], [1.0, 0.0]], "B": [[0.4], [0.0]], "b": [0.1, 0.0], "alpha": 1e-6}
    m, s = model_from_dict(d), np.array([0.4, 0.9])
    cost = affine_sequence_costs(m.A, m.B, m.c, s, CAND, 1.0, 3)
    for seq in itertools.product(range(5), repeat=3):
        z, total = s, 0.0
        for k in seq:
            z = m.A @ z + m.B[:, 0] * CAND[k] + m.c
            total += (z[0] - 1.0) ** 2
        assert cost[seq] == pytest.approx(total)
    held = select_command(m, s, CAND, 1.0, 3)[1]
    assert np.allclose([cost[i, i, i] for i in range(5)], held)
