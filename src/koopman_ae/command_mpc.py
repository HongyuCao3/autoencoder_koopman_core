"""Held-command predictive selection on the affine model (paper Eq. 7).

The one controller implementation shared by ctrl_bench, the `core` closed loop
(E3b) and the synthetic positive control (E7b). A candidate command is held for
H steps inside the rollout, scored by sum_h |y_hat - r|^2 (w_h = 1), and only
the argmin is executed. H = 1 is the greedy arm.
"""
from __future__ import annotations

import numpy as np

from .core import AugmentedKoopmanModel


def lagged_state(history: list[float], lag: int) -> np.ndarray:
    """[y_t, ..., y_(t-lag)]; before turn lag+1 the oldest reading is repeated."""
    return np.array([history[max(len(history) - 1 - k, 0)] for k in range(lag + 1)], dtype=float)


def transitions(ys: list[float], commands: list[float], lag: int) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """(s_t, c_(t+1), s_(t+1)) for one trajectory; commands[t] is what reply t answered."""
    return [(lagged_state(ys[:t], lag), float(commands[t]), lagged_state(ys[: t + 1], lag))
            for t in range(1, len(ys))]


def fit_command_model(trajectories: list[tuple[list[float], list[float]]], lag: int,
                      alpha: float = 1e-6) -> AugmentedKoopmanModel:
    rows = [t for ys, cs in trajectories for t in transitions(ys, cs, lag)]
    Z, c, Zn = (np.array([r[i] for r in rows]) for i in range(3))
    X = np.column_stack([Z, c, np.ones(len(rows))])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(f"command effect not identified: rank {np.linalg.matrix_rank(X)} < {X.shape[1]}")
    return AugmentedKoopmanModel(output_dim=1, alpha=alpha).fit(Z, c[:, None], Zn)


def one_step_residual_sd(model: AugmentedKoopmanModel, trajectories: list[tuple[list[float], list[float]]],
                         lag: int) -> float:
    """Sd of the reading the model leaves unexplained one step ahead, on the data it was fitted on."""
    rows = [t for ys, cs in trajectories for t in transitions(ys, cs, lag)]
    res = np.array([zn[0] - (model.A[0] @ z + model.B[0, 0] * c + model.c[0]) for z, c, zn in rows])
    dof = len(res) - (lag + 3)  # lag + 1 states, the command, the intercept
    if dof < 1:
        raise ValueError(f"{len(res)} transitions leave no degrees of freedom for a residual sd")
    return float(np.sqrt(res @ res / dof))


def model_from_dict(d: dict) -> AugmentedKoopmanModel:
    model = AugmentedKoopmanModel(output_dim=1, alpha=float(d["alpha"]))
    model.A, model.B, model.c = (np.array(d[k], dtype=float) for k in ("K", "B", "b"))
    return model


def model_to_dict(model: AugmentedKoopmanModel) -> dict:
    return {"K": model.A.tolist(), "B": model.B.tolist(), "b": model.c.tolist(), "alpha": model.alpha}


def select_command(model: AugmentedKoopmanModel, state: np.ndarray, candidates, reference: float,
                   horizon: int) -> tuple[int, list[float]]:
    """Index of the cheapest candidate and every cost. Ties go to the candidate
    nearest the reference, so an uninformative model falls back to asking for r."""
    costs = [float(np.sum((model.rollout(state, np.array([c]), horizon)[1][1:, 0] - reference) ** 2))
             for c in candidates]
    best = min(costs)
    tied = [i for i, j in enumerate(costs) if j <= best + 1e-12]
    return min(tied, key=lambda i: abs(candidates[i] - reference)), costs
