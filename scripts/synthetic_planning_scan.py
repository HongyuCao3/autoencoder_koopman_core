#!/usr/bin/env python3
"""When can held-command planning (H = 3) beat one-step selection (H = 1)?

Zero-GPU probe behind E7(b) (docs/experiments/tmlr_identifiability_robustness_plan.md
section 5). Second-order systems y' = a1 y + a2 y_prev + b c + d with the TRUE
model given to the controller, so model error plays no part. d puts the fixed
point of "ask for r" at r = 0.5. Commands lie on 96 points of [0, 1], T = 10.

Unsaturated, H = 1 is already optimal: c acts on y' directly, so one step hits r
up to noise and no longer horizon can do better. Planning can only pay where the
command saturates. The scan measures how often that happens.

Selection is vectorised for speed and checked against command_mpc.select_command.
Writes results/synthetic_planning_scan/ and refuses to overwrite.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from koopman_ae.command_mpc import select_command  # noqa: E402
from koopman_ae.core import AugmentedKoopmanModel  # noqa: E402

OUT = REPO / "results/synthetic_planning_scan"
GRID = np.linspace(0.0, 1.0, 96)
TURNS, NOISE, HORIZON, N_SEEDS, N_TRAJ = 10, 0.05, 3, 20, 100
B_VALUES = (0.73, 0.3, 0.1)  # 0.73 is the 4b sentence_length estimate


def drift(a1, a2, b):
    return 0.5 * (1 - a1 - a2 - b)


def pick(a1, a2, b, y, prev, r, horizon):
    Y, P, cost = np.repeat(y[:, None], 96, 1), np.repeat(prev[:, None], 96, 1), 0.0
    for _ in range(horizon):
        Y, P = a1 * Y + a2 * P + b * GRID + drift(a1, a2, b), Y
        cost = cost + (Y - r[:, None]) ** 2
    return cost.argmin(1)


def episode_cost(a1, a2, b, horizon, seed):
    """Mean squared error over turns 2..T; horizon 0 asks for r. Noise is shared across arms."""
    rng = np.random.default_rng(seed)
    r, y = rng.uniform(0.1, 0.9, N_TRAJ), rng.uniform(0, 1, N_TRAJ)
    noise, prev, total = rng.normal(0, NOISE, (TURNS - 1, N_TRAJ)), y.copy(), 0.0
    for e in noise:
        c = r if horizon == 0 else GRID[pick(a1, a2, b, y, prev, r, horizon)]
        y, prev = a1 * y + a2 * prev + b * c + drift(a1, a2, b) + e, y
        total += ((y - r) ** 2).mean()
    return total / (TURNS - 1)


def check_against_controller() -> int:
    rng = np.random.default_rng(1)
    for _ in range(200):
        a1, a2, b = rng.uniform(0, 1.8), rng.uniform(-0.9, 0.5), rng.choice(B_VALUES)
        y, prev, r = rng.uniform(0, 1, 3)
        m = AugmentedKoopmanModel()
        m.A, m.B, m.c = np.array([[a1, a2], [1, 0]]), np.array([[b], [0]]), np.array([drift(a1, a2, b), 0])
        for h in (1, HORIZON):
            i, costs = select_command(m, np.array([y, prev]), list(GRID), r, h)
            j = pick(a1, a2, b, *(np.array([v]) for v in (y, prev, r)), h)[0]
            assert abs(costs[i] - costs[j]) < 1e-9
    return 200


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"{OUT} exists; refusing to overwrite")
    checked = check_against_controller()
    systems = []
    for a1 in np.round(np.arange(0, 1.9, 0.1), 1):
        for a2 in np.round(np.arange(-0.9, 0.6, 0.1), 1):
            if max(abs(np.roots([1, -a1, -a2]))) >= 1:
                continue
            for b in B_VALUES:
                fixed, greedy, plan = (np.array([episode_cost(a1, a2, b, h, s) for s in range(N_SEEDS)])
                                       for h in (0, 1, HORIZON))
                d = plan - greedy
                half = 2.093 * d.std(ddof=1) / np.sqrt(N_SEEDS)  # t, 19 df
                systems.append({"a1": float(a1), "a2": float(a2), "b": b, "fixed_target": fixed.mean(),
                                "greedy_h1": greedy.mean(), "kompas": plan.mean(),
                                "kompas_minus_greedy": d.mean(), "ci95": [d.mean() - half, d.mean() + half]})
    summary = {}
    for b in B_VALUES:
        s = [x for x in systems if x["b"] == b]
        summary[str(b)] = {"n_systems": len(s), "planning_better": sum(x["ci95"][1] < 0 for x in s),
                           "planning_worse": sum(x["ci95"][0] > 0 for x in s),
                           "greedy_better_than_fixed": sum(x["greedy_h1"] < x["fixed_target"] for x in s),
                           "best_ratio_kompas_over_greedy": min(x["kompas"] / x["greedy_h1"] for x in s)}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(
        {"horizon": HORIZON, "turns": TURNS, "noise": NOISE, "n_seeds": N_SEEDS, "n_trajectories": N_TRAJ,
         "states_checked_against_select_command": checked, "by_b": summary, "systems": systems}, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
