"""The joint copy-mode operator: it reduces to the scalar one, and it uses the pull between readings."""
import numpy as np
import pytest

from koopman_ae.joint_koopman import best_command, command_grid, fit_joint
from koopman_ae.switched_koopman import fit_switched, hit_probabilities

CAND = [0.6, 0.8, 1.0, 1.2, 1.4]
NAMES = ("y", "y_prev", "c", "c_prev", "y_next")


def simulate(B, n=1500, sd=0.05, seed=0):
    rng, B, rows = np.random.default_rng(seed), np.array(B, float), []
    d = len(B)
    for _ in range(n):
        y = y0 = rng.uniform(0.5, 1.6, d)
        c0, mode = np.ones(d), False
        for t in range(3):
            c = rng.choice(CAND, d)
            copied = bool(rng.random() < (0.7 if t and np.allclose(c, c0) else 0.15))
            new = y if copied else 0.2 * y + B @ c + rng.normal(0, sd, d)
            rows.append(dict(group="g", first=t == 0, mode=mode, copied=copied,
                             **{k: list(map(float, v)) for k, v in zip(NAMES, (y, y0, c, c0, new))}))
            y, y0, c0, mode = new, y, c, copied
    return rows


def test_one_reading_equals_the_scalar_model():
    rows = simulate([[0.7]])
    scalar = fit_switched([{**r, **{n: r[n][0] for n in NAMES}} for r in rows])["g"]
    joint = fit_joint(rows)["g"]
    for mode, first in [(False, True), (True, False), (False, False)]:
        want = hit_probabilities(scalar, (0.7, 0.9), 1.2, mode, first, np.array(CAND), 0.95, 1.05, 1, None)
        got = joint.hit_probability(np.array(CAND)[:, None], np.array([0.7, 0.9]), [1.2], mode, first, np.array([0.95]), np.array([1.05]))
        assert np.allclose(got, want, atol=1e-9)


def test_fit_recovers_the_pull_and_keeps_residual_rows():
    B = [[0.8, 0.3], [0.5, 0.4]]
    m = fit_joint(simulate(B))["g"]
    assert np.allclose(m.B, B, atol=0.03)
    assert m.residuals.shape[1] == 2


def test_the_joint_choice_beats_separate_choices_when_commands_pull_on_each_other():
    B = np.array([[0.6, 0.3], [0.5, 0.3]])
    rows = simulate(B)
    joint = fit_joint(rows)["g"]
    each = [fit_switched([{**r, **{n: r[n][k] for n in NAMES}} for r in rows])["g"] for k in range(2)]
    lo, hi, target, cand = np.full(2, 0.93), np.full(2, 1.07), np.ones(2), command_grid([CAND, CAND])
    rng, gain = np.random.default_rng(1), []
    for _ in range(60):
        y = rng.uniform(0.5, 1.6, 2)
        p = joint.hit_probability(cand, np.r_[y, y], [1.0, 1.0], False, True, lo, hi)
        alone = [CAND[int(np.argmax(hit_probabilities(each[k], (y[k], y[k]), 1.0, False, True, np.array(CAND), 0.93, 1.07, 1, None)))]
                 for k in range(2)]
        true = [(np.abs(0.2 * y + B @ c + np.random.default_rng(2).normal(0, 0.05, (4000, 2)) - 1) <= 0.07).all(1).mean()
                for c in (cand[best_command(p, cand, target)], np.array(alone))]
        gain.append(true[0] - true[1])
    assert np.mean(gain) > 0.05


def test_ties_fall_back_to_the_target_and_unvaried_commands_are_refused():
    cand = command_grid([CAND, CAND])
    assert cand[best_command(np.zeros(25), cand, np.ones(2))].tolist() == [1.0, 1.0]
    with pytest.raises(ValueError, match="identify"):
        fit_joint([{**r, "c": [1.0, 1.0]} for r in simulate([[0.8, 0.3], [0.5, 0.4]], n=50)])
