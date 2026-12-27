#!/usr/bin/env python3
"""E7(b): does the shared controller win when a system does have feedback headroom?

Plan and gate: docs/experiments/tmlr_identifiability_robustness_plan.md section 5.
Start: the lag-3 K, B fitted on the sampled sentence_length excitation (mean of three
seeds). The self-persistence row is scaled up until "ask for r" overshoots; noise is the
measured one-step residual sd. The controller never sees the true system: each seed fits
its own model on simulated random commands and selects with command_mpc.select_command,
the code behind ctrl_bench and E3b. Settings are those of E3b (T = 10, H = 6, 96
commands). Writes results/synthetic_positive_control/ and refuses to overwrite.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from koopman_ae.command_mpc import (fit_command_model, lagged_state, model_from_dict, model_to_dict,  # noqa: E402
                                    one_step_residual_sd, select_command)

OUT = REPO / "results/synthetic_positive_control"
EXCITATION = "persona_drift_control/outputs/core_excite_sampled_sentence_length_{}/trajectories.jsonl"
LAG, HORIZON, TURNS, N_SEEDS, N_TRAJ, N_FIT = 3, 6, 10, 20, 42, 210
GRID = np.linspace(0.0, 1.0, 96)
PERSISTENCE = (None, 0.3, 0.6, 0.8)  # sum of the self-persistence row; None = as measured
PRIMARY = 0.6
ARMS = ("fixed_target", "calibrated", "greedy_h1", "kompas", "greedy_h1_wrong_sign")


def measured_system() -> tuple[np.ndarray, float, float]:
    rows, gains, sds = [], [], []
    for s in range(3):
        by_traj: dict[str, list[dict]] = {}  # same rows as run_core_closed_loop.fit_on_excitation
        for r in map(json.loads, (REPO / EXCITATION.format(s)).open()):
            if r["topic_split"] != "test":
                by_traj.setdefault(r["trajectory_id"], []).append(r)
        data = [([r["normalized_output"] for r in t], [r["command_norm"] for r in t])
                for t in (sorted(t, key=lambda r: r["turn"]) for t in by_traj.values())]
        model = fit_command_model(data, LAG)
        rows.append(model.A[0])
        gains.append(model.B[0, 0])
        sds.append(one_step_residual_sd(model, data, LAG))
    return np.mean(rows, 0), float(np.mean(gains)), float(np.mean(sds))


def step(row, b, d, ys, c, e):
    return float(row @ lagged_state(ys, LAG) + b * c + d + e)


def simulate_excitation(row, b, d, sd, rng):
    data = []
    for _ in range(N_FIT):
        ys, cs = [float(rng.uniform(0, 1))], [0.5]
        for _ in range(TURNS - 1):
            cs.append(float(rng.choice(GRID)))
            ys.append(step(row, b, d, ys, cs[-1], rng.normal(0, sd)))
        data.append((ys, cs))
    return data


def run_seed(row, b, d, sd, seed) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng([seed, 7])
    model = fit_command_model(simulate_excitation(row, b, d, sd, rng), LAG)
    wrong = model_from_dict(model_to_dict(model))
    wrong.B = -wrong.B
    refs, starts = rng.uniform(0.1, 0.9, N_TRAJ), rng.uniform(0, 1, N_TRAJ)
    noise = rng.normal(0, sd, (N_TRAJ, TURNS - 1))  # shared by every arm
    out = {}
    for arm in ARMS:
        errors = []
        for r, y0, es in zip(refs, starts, noise):
            ys = [float(y0)]
            held = GRID[select_command(model, lagged_state([r], LAG), GRID, r, 1)[0]] if arm == "calibrated" else r
            for e in es:
                c = held
                if arm not in ("fixed_target", "calibrated"):
                    c = GRID[select_command(wrong if arm.endswith("wrong_sign") else model, lagged_state(ys, LAG),
                                            GRID, r, HORIZON if arm == "kompas" else 1)[0]]
                ys.append(step(row, b, d, ys, c, e))
            errors.append(np.array(ys[1:]) - r)
        out[arm] = (float(np.abs(errors).mean()), float(np.square(errors).mean()))
    return out


def paired(x, y) -> dict:
    d = np.asarray(x) - np.asarray(y)
    half = 2.093 * d.std(ddof=1) / np.sqrt(len(d))  # t, 19 df
    return {"diff": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--persistence", type=float, default=None, help="one level; omit with --measured")
    ap.add_argument("--measured", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="one seed, no file")
    args = ap.parse_args()
    if args.measured == (args.persistence is not None) or (args.persistence not in PERSISTENCE):
        ap.error(f"give --measured or --persistence in {PERSISTENCE[1:]}")
    path = OUT / f"persistence_{'measured' if args.measured else args.persistence}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; refusing to overwrite")
    row, b, sd = measured_system()
    measured = float(row.sum())
    if not args.measured:
        row = row * args.persistence / measured
    d = 0.5 * (1 - row.sum() - b)  # asking for 0.5 rests at 0.5: no built-in bias for feedback to exploit
    radius = float(max(abs(np.linalg.eigvals(np.vstack([row, np.eye(LAG, LAG + 1)])))))
    print(f"row {np.round(row, 3)} sum {row.sum():.3f} (measured {measured:.3f})  b {b:.3f}  sd {sd:.4f}  "
          f"radius {radius:.3f}  steady-state gain of the request {b / (1 - row.sum()):.2f}", flush=True)
    runs = [run_seed(row, b, d, sd, s) for s in range(1 if args.smoke else N_SEEDS)]
    print({a: round(float(np.mean([x[a][0] for x in runs])), 4) for a in ARMS})
    if args.smoke:
        return
    pairs = [("greedy_h1", "fixed_target"), ("kompas", "fixed_target"), ("kompas", "greedy_h1"),
             ("greedy_h1", "calibrated"), ("calibrated", "fixed_target"), ("greedy_h1_wrong_sign", "fixed_target")]
    report = {"row": row.tolist(), "b": b, "d": d, "noise_sd": sd, "spectral_radius": radius,
              "primary": args.persistence == PRIMARY, "n_seeds": N_SEEDS, "n_trajectories": N_TRAJ,
              "arms": {a: {"mae": float(np.mean([x[a][0] for x in runs])),
                           "mae_sd": float(np.std([x[a][0] for x in runs], ddof=1)),
                           "mse": float(np.mean([x[a][1] for x in runs]))} for a in ARMS},
              "pairs_mae": {f"{p} - {q}": paired([x[p][0] for x in runs], [x[q][0] for x in runs]) for p, q in pairs},
              "pairs_mse": {f"{p} - {q}": paired([x[p][1] for x in runs], [x[q][1] for x in runs]) for p, q in pairs}}
    report["gate_passed"] = report["pairs_mae"]["greedy_h1 - fixed_target"]["ci95"][1] < 0 if report["primary"] else None
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("x") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report["pairs_mae"], indent=1), "gate", report["gate_passed"])


if __name__ == "__main__":
    main()
