#!/usr/bin/env python3
"""E3b table: tracking error of the `core` closed-loop arms, paired by prompt.

Spec: docs/experiments/tmlr_identifiability_robustness_plan.md section 2 (E3b).
Main measure: mean |y - r| over the replies a command could move (turns 2..T);
last-turn |y - r|, squared error and signed bias are written beside it. Each arm
is averaged over the three seeds, then prompts are resampled (2000 draws,
default_rng(0)). Units: words for sentence_length, probability for sentiment.

Zero GPU; reads persona_drift_control/outputs/core_closed_loop_*, writes
results/core_closed_loop/summary.json and refuses to overwrite.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "results/core_closed_loop/summary.json"
SEEDS = (0, 1, 2)
ARMS = ("fixed_target", "error", "calibrated", "greedy_h1", "kompas")
CONTRASTS = (("greedy_h1", "fixed_target"), ("kompas", "fixed_target"), ("calibrated", "fixed_target"),
             ("greedy_h1", "calibrated"), ("kompas", "calibrated"), ("kompas", "greedy_h1"))
TASKS = {"sentence_length": 95.0, "sentiment": 1.0}  # normalised unit -> reported unit
MEASURES = {"abs_error": lambda e: np.abs(e[..., 1:]).mean(-1), "abs_error_last": lambda e: np.abs(e[..., -1]),
            "squared_error": lambda e: (e[..., 1:] ** 2).mean(-1), "bias": lambda e: e[..., 1:].mean(-1)}


def errors(short: str, arm: str) -> tuple[list[str], np.ndarray]:
    """(prompt ids, y - r as seed x prompt x turn); the turn-1 command is the target."""
    out = []
    for seed in SEEDS:
        path = REPO / f"persona_drift_control/outputs/core_closed_loop_{short}_{arm}_s{seed}/trajectories.jsonl"
        by: dict[str, dict[int, dict]] = {}
        for r in map(json.loads, path.open()):
            by.setdefault(r["trajectory_id"], {})[r["turn"]] = r
        ids = sorted(by)
        out.append([[by[i][t]["normalized_output"] - by[i][1]["command_norm"] for t in sorted(by[i])] for i in ids])
    return ids, np.array(out)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"{OUT} exists; refusing to overwrite")
    summary = {}
    for short, unit in TASKS.items():
        loaded = {a: errors(short, a) for a in ARMS}
        ids = loaded[ARMS[0]][0]
        assert all(v[0] == ids for v in loaded.values())
        e = {a: unit * v[1] for a, v in loaded.items()}
        draws = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
        summary[short] = {"n_prompts": len(ids), "n_seeds": len(SEEDS)}
        for name, f in MEASURES.items():
            m = {a: f(e[a]) for a in ARMS}
            cell = {"arms": {a: {"mean": float(v.mean()), "sd_over_seeds": float(v.mean(1).std(ddof=1))}
                             for a, v in m.items()}, "contrasts": {}}
            for a, b in CONTRASTS:
                d = (m[a] - m[b]).mean(0)
                lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
                cell["contrasts"][f"{a}_minus_{b}"] = {"point": float(d.mean()), "ci95": [float(lo), float(hi)]}
            summary[short][name] = cell
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    for short, s in summary.items():
        print(short, {a: round(v["mean"], 4) for a, v in s["abs_error"]["arms"].items()})
        for k, v in s["abs_error"]["contrasts"].items():
            print(f"  {k}: {v['point']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
