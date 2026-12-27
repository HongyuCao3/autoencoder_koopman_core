"""E7(b): the check must be able to fail, or passing it says nothing."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import synthetic_positive_control as S


def test_feedback_wins_on_a_persistent_system_and_a_broken_controller_loses(monkeypatch):
    monkeypatch.setattr(S, "N_TRAJ", 8)
    monkeypatch.setattr(S, "N_FIT", 40)
    row, b = np.array([0.6, 0.0, 0.0, 0.0]), 0.7
    out = S.run_seed(row, b, 0.5 * (1 - 0.6 - b), 0.05, 0)
    assert out["greedy_h1"][0] < 0.6 * out["fixed_target"][0]
    assert out["greedy_h1_wrong_sign"][0] > out["fixed_target"][0]
