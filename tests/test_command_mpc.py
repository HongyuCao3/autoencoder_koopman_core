"""The held-command controller shared by ctrl_bench, E3b and E7(b)."""
import numpy as np
import pytest

from koopman_ae.command_mpc import (fit_command_model, lagged_state, model_from_dict, model_to_dict,
                                    one_step_residual_sd, select_command, transitions)
from koopman_ae.core import AugmentedKoopmanModel


def simulate(n, turns, rng, a=0.6, a1=0.2, b=0.3, d=0.05):
    out = []
    for _ in range(n):
        ys, cs = [float(rng.uniform(0.3, 1.7))], [1.0]
        for _ in range(turns - 1):
            c = float(rng.uniform(0.6, 1.4))
            prev = ys[-2] if len(ys) > 1 else ys[-1]
            ys.append(a * ys[-1] + a1 * prev + b * c + d)
            cs.append(c)
        out.append((ys, cs))
    return out


def test_fit_recovers_the_command_effect():
    m = fit_command_model(simulate(40, 5, np.random.default_rng(0)), lag=1)
    assert np.allclose(m.A, [[0.6, 0.2], [1.0, 0.0]], atol=1e-4)
    assert np.allclose(m.B[:, 0], [0.3, 0.0], atol=1e-4)


def test_residual_sd_recovers_the_planted_noise():
    rng = np.random.default_rng(1)
    data = []
    for _ in range(300):
        ys, cs = [float(rng.uniform(0.3, 1.7))], [1.0]
        for _ in range(4):
            cs.append(float(rng.uniform(0.6, 1.4)))
            ys.append(0.5 * ys[-1] + 0.4 * cs[-1] + 0.1 * rng.standard_normal())
        data.append((ys, cs))
    assert one_step_residual_sd(fit_command_model(data, 1), data, 1) == pytest.approx(0.1, rel=0.08)


def test_transition_pairs_each_reply_with_the_command_it_answered():
    rows = transitions([1.0, 2.0, 3.0], [9.0, 0.5, 0.7], lag=1)
    assert [(z.tolist(), c, zn.tolist()) for z, c, zn in rows] == [
        ([1.0, 1.0], 0.5, [2.0, 1.0]), ([2.0, 1.0], 0.7, [3.0, 2.0])]
    assert lagged_state([4.0], 2).tolist() == [4.0, 4.0, 4.0]


def test_constant_command_is_refused():
    with pytest.raises(ValueError, match="not identified"):
        fit_command_model([([1.0, 1.2, 0.9, 1.1], [1.0] * 4), ([0.7, 0.8, 1.3, 1.0], [1.0] * 4)], lag=1)


def test_costs_match_the_closed_form_rollout():
    m = AugmentedKoopmanModel()
    m.A, m.B, m.c = np.array([[0.5, 0.3], [1.0, 0.0]]), np.array([[0.4], [0.0]]), np.array([0.1, 0.0])
    s, cand = np.array([0.4, 0.9]), [0.6, 1.0, 1.4]
    i, costs = select_command(m, s, cand, 1.0, 3)
    expected = []
    for c in cand:
        total, z = 0.0, s
        for _ in range(3):
            z = m.A @ z + m.B[:, 0] * c + m.c
            total += (z[0] - 1.0) ** 2
        expected.append(total)
    assert np.allclose(costs, expected) and i == int(np.argmin(expected))
    again = model_from_dict(model_to_dict(m))
    assert select_command(again, s, cand, 1.0, 3) == (i, costs)


def test_horizon_changes_the_choice_and_uninformative_model_asks_for_r():
    m = AugmentedKoopmanModel()
    m.A, m.B, m.c = np.array([[0.9]]), np.array([[0.4]]), np.array([0.0])
    cand = list(np.linspace(0.0, 2.0, 21))
    greedy = cand[select_command(m, np.array([0.2]), cand, 1.0, 1)[0]]
    planned = cand[select_command(m, np.array([0.2]), cand, 1.0, 3)[0]]
    assert greedy > planned
    m.B = np.array([[0.0]])
    assert cand[select_command(m, np.array([0.2]), cand, 1.0, 3)[0]] == pytest.approx(1.0)
