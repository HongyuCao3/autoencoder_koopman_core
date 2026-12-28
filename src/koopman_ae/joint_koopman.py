"""Copy-mode Koopman operator for several readings of one reply, one step ahead.

State s_t = [y_t, y_(t-1)] with y in R^D, command c in R^D. A reply repeats the
previous one with probability p, else y_(t+1) = K s_t + B c + b + e. B's
off-diagonal entries are the pull of one command on the other reading, and e is
drawn as a whole vector, so the readings keep their joint noise. With D = 1 the
fit and the hit probability equal switched_koopman's at horizon 1.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .switched_koopman import fit_huber, fit_logistic, sigmoid


def copy_features(c, c_prev, y, mode: bool, first: bool) -> np.ndarray:
    """c: (n, D). Same columns as the scalar model, with change and distance kept per reading."""
    c = np.atleast_2d(np.asarray(c, float))
    change, err, one = np.abs(c - np.asarray(c_prev, float)), np.abs(c - np.asarray(y, float)), np.ones((len(c), 1))
    same = (change < 1e-9).all(1, keepdims=True).astype(float)
    return np.hstack([0 * one if first else same, 0 * change if first else np.minimum(change, 1.0), one * float(first),
                      one * float(mode), (err < 1e-9).all(1, keepdims=True).astype(float), np.minimum(err, 1.0)])


@dataclass
class JointKoopman:
    theta: np.ndarray       # (2D + D + 1, D): columns y_t, y_(t-1), c, 1 -> y_(t+1)
    residuals: np.ndarray   # (n, D), rows kept whole
    copy_weights: np.ndarray
    copy_intercept: float

    @property
    def B(self) -> np.ndarray:
        """B[i, j]: effect of command j on reading i."""
        d = self.theta.shape[1]
        return self.theta[2 * d:3 * d].T

    def hit_probability(self, cand: np.ndarray, state: np.ndarray, c_prev, mode: bool, first: bool,
                        lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """P(the next reply is rewritten and every reading is in its range), one value per row of cand."""
        cand = np.atleast_2d(np.asarray(cand, float))
        d = cand.shape[1]
        mean = np.hstack([np.tile(state, (len(cand), 1)), cand, np.ones((len(cand), 1))]) @ self.theta
        y = mean[:, None] + self.residuals[None]
        inside = ((y >= lo) & (y <= hi)).all(-1).mean(1)
        p = sigmoid(copy_features(cand, c_prev, state[:d], mode, first) @ self.copy_weights + self.copy_intercept)
        return (1.0 - p) * inside


def fit_joint(rows: list[dict]) -> dict[str, JointKoopman]:
    """rows: group, y, y_prev, c, c_prev (length-D lists), mode, first, copied, y_next. Copy slopes are pooled over groups."""
    groups = sorted({r["group"] for r in rows})
    F = np.array([[*copy_features(r["c"], r["c_prev"], r["y"], r["mode"], r["first"])[0],
                   *[float(r["group"] == g) for g in groups], 1.0] for r in rows])
    w = fit_logistic(F, np.array([float(r["copied"]) for r in rows]))
    n_common, out = F.shape[1] - len(groups) - 1, {}
    for j, g in enumerate(groups):
        mine = [r for r in rows if r["group"] == g and not r["copied"]]
        X = np.array([[*r["y"], *r["y_prev"], *r["c"], 1.0] for r in mine])
        d = len(rows[0]["c"])
        if len(mine) < 2 * X.shape[-1] or np.linalg.matrix_rank(X[:, 2 * d:]) < d + 1:
            raise ValueError(f"{g}: {len(mine)} rewritten replies do not identify the command effects")
        Y = np.array([r["y_next"] for r in mine])
        theta = np.column_stack([fit_huber(X, Y[:, k])[0] for k in range(d)])
        out[g] = JointKoopman(theta, Y - X @ theta, w[:n_common], float(w[n_common + j] + w[-1]))
    return out


def command_grid(per_reading: list[list[float]]) -> np.ndarray:
    return np.array(list(itertools.product(*per_reading)), float)


def best_command(value: np.ndarray, cand: np.ndarray, target: np.ndarray, tol: float = 1e-12) -> int:
    """Row with the highest value; ties go nearest the target."""
    tied = np.flatnonzero(value >= value.max() - tol)
    return int(min(tied, key=lambda i: float(np.abs(cand[i] - target).sum())))
