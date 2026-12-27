"""E5: the rollout must use the sent commands, and skill must separate a right model from a useless one."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/ctrl_bench"))
import prediction as E
from koopman_ae.command_mpc import fit_command_model


def trajectories(n, rng, noise):
    out = []
    for k in range(n):
        y, c = [float(rng.uniform(0, 2))], [1.0]
        for _ in range(4):
            c.append(float(rng.uniform(0.6, 1.4)))
            y.append(0.7 * y[-1] + 0.4 * c[-1] + noise * float(rng.standard_normal()))
        out.append({"column": "x", "group": "x/word", "prompt": f"p{k}", "y": y, "c": c})
    return out


def test_skill_is_one_for_the_true_system_and_not_positive_for_noise():
    rng = np.random.default_rng(0)
    train, test = trajectories(60, rng, 0.0), trajectories(40, rng, 0.0)
    model = fit_command_model([(t["y"], t["c"]) for t in train], 1)
    good = E.score([E.predict(model, train, test)], draws=200)
    assert good["skill"] > 0.999 and good["n_rows"] == 40 * 2 * 3
    for t in train + test:
        t["y"] = rng.normal(1, 0.3, 5).tolist()
    noise_model = fit_command_model([(t["y"], t["c"]) for t in train], 1)
    assert E.score([E.predict(noise_model, train, test)], draws=200)["skill"] < 0.05
