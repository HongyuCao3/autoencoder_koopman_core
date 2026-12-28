"""Stochastic Koopman operator with a copy mode, and full enumeration of command sequences on it.

A reply either repeats the previous one (copy) or is rewritten. For any
observable g of the state s_t = [y_t, y_(t-1)],

    E[g(s_(t+1)) | s_t, c] = p(.) g([y_t, y_t]) + (1 - p(.)) E_e[g(K s_t + B c + b + e)].

The second term is the paper's affine Koopman command model with its residuals
e, fitted on rewritten replies only (Huber); the first is the identity on the
reading. p is logistic in the change of command, the distance from command to
reading, whether the last reply was itself a copy, and the group. Commands,
readings and limits are all divided by the item's scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_COMMON = 6


def copy_features(c, c_prev, y, mode, first: bool) -> np.ndarray:
    """Last axis: same command, size of the change, first rewrite, last reply was a copy, asks for the reading, distance."""
    c, c_prev, y, mode = np.broadcast_arrays(np.asarray(c, float), c_prev, y, mode)
    change, err = np.abs(c - c_prev), np.abs(c - y)
    zero = np.zeros(c.shape)
    return np.stack([zero if first else (change < 1e-9).astype(float), zero if first else np.minimum(change, 1.0),
                     zero + float(first), mode.astype(float), (err < 1e-9).astype(float), np.minimum(err, 1.0)], -1)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(X: np.ndarray, t: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """Newton steps on the ridge-penalised log loss; the last column is an unpenalised intercept."""
    w, pen = np.zeros(X.shape[1]), np.full(X.shape[1], ridge)
    pen[-1] = 1e-6
    for _ in range(100):
        p = sigmoid(X @ w)
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.diag(pen), X.T @ (p - t) + pen * w)
        w = w - step
        if np.abs(step).max() < 1e-9:
            return w
    raise RuntimeError("copy model did not converge")


def fit_huber(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    weight = np.ones(len(y))
    for _ in range(30):
        theta = np.linalg.solve((X * weight[:, None]).T @ X + ridge * np.eye(X.shape[1]), X.T @ (weight * y))
        res = y - X @ theta
        scale = max(1.4826 * float(np.median(np.abs(res))), 1e-3)
        weight = np.minimum(1.0, 1.345 * scale / np.maximum(np.abs(res), 1e-12))
    return theta, np.sort(res)


@dataclass
class SwitchedKoopman:
    K: np.ndarray           # y_(t+1) on [y_t, y_(t-1)] when the reply is rewritten
    B: float
    b: float
    residuals: np.ndarray   # sorted, of the rewritten replies
    copy_weights: np.ndarray
    copy_intercept: float

    def p_copy(self, c, c_prev, y, mode, first: bool) -> np.ndarray:
        return sigmoid(copy_features(c, c_prev, y, mode, first) @ self.copy_weights + self.copy_intercept)

    def rewrite_mean(self, y, y_prev, c):
        return self.K[0] * y + self.K[1] * y_prev + self.B * c + self.b

    def p_hit(self, mean: np.ndarray, lo: float, hi: float) -> np.ndarray:
        e = self.residuals
        return (np.searchsorted(e, hi - mean, "right") - np.searchsorted(e, lo - mean, "left")) / len(e)

    def to_dict(self) -> dict:
        return {"K": self.K.tolist(), "B": self.B, "b": self.b, "residuals": self.residuals.tolist(),
                "copy_weights": self.copy_weights.tolist(), "copy_intercept": self.copy_intercept}

    @classmethod
    def from_dict(cls, d: dict) -> "SwitchedKoopman":
        return cls(np.array(d["K"]), d["B"], d["b"], np.array(d["residuals"]), np.array(d["copy_weights"]),
                   d["copy_intercept"])


def fit_switched(rows: list[dict]) -> dict[str, SwitchedKoopman]:
    """rows: group, y, y_prev, c, c_prev, mode, first, copied, y_next. One copy model, one (K, B, b) per group."""
    groups = sorted({r["group"] for r in rows})
    X = np.array([[*copy_features(r["c"], r["c_prev"], r["y"], r["mode"], r["first"]),
                   *[float(r["group"] == g) for g in groups], 1.0] for r in rows])
    w = fit_logistic(X, np.array([float(r["copied"]) for r in rows]))
    out = {}
    for j, g in enumerate(groups):
        mine = [r for r in rows if r["group"] == g and not r["copied"]]
        D = np.array([[r["y"], r["y_prev"], r["c"], 1.0] for r in mine])
        if len(mine) < 8 or np.std(D[:, 2]) == 0:
            raise ValueError(f"{g}: {len(mine)} rewritten replies do not identify the command effect")
        theta, res = fit_huber(D, np.array([r["y_next"] for r in mine]))
        out[g] = SwitchedKoopman(theta[:2], float(theta[2]), float(theta[3]), res, w[:N_COMMON],
                                 float(w[N_COMMON + j] + w[-1]))
    return out


def hit_probabilities(model: SwitchedKoopman, state: tuple[float, float], c_prev: float, mode: bool, first: bool,
                      cand: np.ndarray, lo: float, hi: float, horizon: int, rng, scenarios: int = 256) -> np.ndarray:
    """P(at least one reading in [lo, hi] within `horizon` turns) for all len(cand)**horizon sequences.

    Shape (C,)*horizon. The current reading is a miss. The last turn is exact;
    earlier ones average the operator over residual and copy draws that every
    sequence shares.
    """
    C, S = len(cand), scenarios if horizon > 1 else 1
    y, y0 = (np.full((1, S), float(v)) for v in state)
    m, alive, prev = np.full((1, S), bool(mode)), np.ones((1, S)), np.array([float(c_prev)])
    c = np.asarray(cand, float)[None, :, None]
    for h in range(horizon):
        Y, Y0, M, W = (a[:, None, :] for a in (y, y0, m, alive))
        p = model.p_copy(c, prev[:, None, None], Y, M, first and h == 0)
        mean = model.rewrite_mean(Y, Y0, c)
        if h == horizon - 1:
            miss = W * (1.0 - (1.0 - p) * model.p_hit(mean, lo, hi))
            return 1.0 - miss.mean(-1).reshape((C,) * horizon)
        copied = rng.random(S) < p
        new = np.where(copied, Y, mean + rng.choice(model.residuals, S))
        n = len(prev) * C
        alive = (W * (copied | (new < lo) | (new > hi))).reshape(n, S)
        y, y0, m = new.reshape(n, S), np.broadcast_to(Y, new.shape).reshape(n, S), copied.reshape(n, S)
        prev = np.tile(np.asarray(cand, float), len(prev))
    raise ValueError("horizon must be at least 1")


def first_of_best(value: np.ndarray, cand: np.ndarray, reference: float, tol: float = 1e-12) -> tuple[int, np.ndarray]:
    """First command of the best sequence, and the best value behind each first command; ties go nearest the reference."""
    per_first = value.reshape(len(cand), -1).max(1)
    tied = np.flatnonzero(per_first >= per_first.max() - tol)
    return int(min(tied, key=lambda i: abs(cand[i] - reference))), per_first


def affine_sequence_costs(K: np.ndarray, B: np.ndarray, b: np.ndarray, state: np.ndarray, cand: np.ndarray,
                          reference: float, horizon: int) -> np.ndarray:
    """sum_h (y_hat - r)^2 for all command sequences on the original affine model, no copy mode."""
    s, cost, cand = np.asarray(state, float)[None], np.zeros(1), np.asarray(cand, float)
    for _ in range(horizon):
        s = ((s @ K.T + b)[:, None] + cand[None, :, None] * np.asarray(B)[:, 0]).reshape(-1, K.shape[0])
        cost = np.repeat(cost, len(cand)) + (s[:, 0] - reference) ** 2
    return cost.reshape((len(cand),) * horizon)
