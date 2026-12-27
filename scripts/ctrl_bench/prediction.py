#!/usr/bin/env python3
"""E5: how well does the fitted command model predict, on excitation and under control?

ctrl_bench_rerun_plan.md section 5. Skill_H, H = 3 (the kompas horizon), lag 1, readings
divided by r. Two conditions per model tag and column:
  excite        held out: five prompt-disjoint folds of the excite trajectories, refitted
  <control arm> eval prompts, never fitted on; the very models the controller used
Rollouts start after turn 1 and turn 2 with the controller's own padded state and are fed
the commands actually sent. Nulls are fitted on the same excite rows as the model and get
the turn and the command. Seeds are pooled; intervals resample prompts. Reads outputs only.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
import common as C  # noqa: E402
from koopman_ae.command_mpc import fit_command_model, lagged_state, model_from_dict  # noqa: E402
from surrogate_eval import best_null, make_folds, skill_from_squared_errors, trivial_nulls  # noqa: E402
from surrogate_eval.skill import DegenerateNullError  # noqa: E402

ARMS = ("fixed_target", "greedy_h1", "kompas")
STARTS = (1, 2)
SEEDS = (0, 1, 2)


def load(tag: str, arm: str, seed: int) -> list[dict]:
    by: dict[str, list[dict]] = {}
    for line in (C.run_dir(C.OUT_ROOT, tag, arm, seed) / "rows.jsonl").open():
        r = json.loads(line)
        by.setdefault(r["item_id"], []).append(r)
    out = []
    for t in by.values():
        t.sort(key=lambda r: r["turn"])
        s = max(t[0]["reference"], 1)
        out.append({"column": t[0]["column"], "group": f"{t[0]['column']}/{t[0]['unit']}", "prompt": t[0]["prompt_key"],
                    "y": [r["y"] / s for r in t], "c": [r["command"] / s for r in t]})
    return out


def windows(model, traj: dict) -> list[tuple]:
    """(prompt, turn, command, truth, prediction) for each step of each H-step rollout."""
    rows = []
    for start in STARTS:
        z = lagged_state(traj["y"][:start], C.LAG)
        for t in range(start, start + C.HORIZON):
            z = model.A @ z + model.B[:, 0] * traj["c"][t] + model.c
            rows.append((traj["prompt"], t + 1, traj["c"][t], traj["y"][t], float(z[0])))
    return rows


def panel(rows: list[tuple]) -> dict[str, np.ndarray]:
    return {"turn_next": np.array([r[1] for r in rows], float), "command": np.array([r[2] for r in rows], float),
            "y_next": np.array([r[3] for r in rows], float)}


def predict(model, train: list[dict], test: list[dict]) -> dict:
    rows = [w for t in test for w in windows(model, t)]
    fitted = [w for t in train for w in windows(model, t)]
    nulls = trivial_nulls(panel(fitted), panel(rows), exogenous=("turn_next", "command"))
    return {"prompt": [r[0] for r in rows], "y": np.array([r[3] for r in rows]),
            "model": np.array([r[4] for r in rows]), **nulls}


def score(parts: list[dict], draws: int = 2000) -> dict:
    y, pred = (np.concatenate([p[k] for p in parts]) for k in ("y", "model"))
    nulls = {k: np.concatenate([p[k] for p in parts]) for k in ("const", "turn_mean", "stateless")}
    name, null = best_null(nulls, y)
    sm, sn = (pred - y) ** 2, (null - y) ** 2
    prompts, g = np.unique(np.concatenate([p["prompt"] for p in parts]), return_inverse=True)
    out = {"best_null": name, "rmse_model": float(np.sqrt(sm.mean())), "rmse_null": float(np.sqrt(sn.mean())),
           "n_prompts": len(prompts), "n_rows": len(y), "skill": None}
    try:
        out["skill"] = skill_from_squared_errors(sm, sn, horizon=C.HORIZON)
    except DegenerateNullError:
        return out
    w = np.random.default_rng(0).multinomial(len(prompts), np.full(len(prompts), 1 / len(prompts)), size=draws)
    num, den = w @ np.bincount(g, sm), w @ np.bincount(g, sn)
    ok = den > 0
    out["ci95"] = np.percentile(1 - num[ok] / den[ok], [2.5, 97.5]).tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    parts: dict[tuple[str, str], list[dict]] = {}
    for seed in SEEDS:
        excite = load(args.tag, "excite", seed)
        models = json.loads((C.run_dir(C.OUT_ROOT, args.tag, "excite", seed) / "command_models.json").read_text())
        control = {a: load(args.tag, a, seed) for a in ARMS}
        for group in sorted({t["group"] for t in excite}):
            fit = [t for t in excite if t["group"] == group]
            column = fit[0]["column"]
            for fold in make_folds([t["prompt"] for t in fit], 5, purpose="report", seed=seed):
                train, test = [fit[i] for i in fold["train_rows"]], [fit[i] for i in fold["test_rows"]]
                model = fit_command_model([(t["y"], t["c"]) for t in train], C.LAG, C.ALPHA)
                parts.setdefault((column, "excite"), []).append(predict(model, train, test))
            for a in ARMS:
                test = [t for t in control[a] if t["group"] == group]
                if test:
                    parts.setdefault((column, a), []).append(predict(model_from_dict(models[group]), fit, test))
    report = {"tag": args.tag, "horizon": C.HORIZON, "lag": C.LAG, "seeds": SEEDS, "provenance": C.provenance(),
              "columns": {}}
    for (column, cond), p in sorted(parts.items()):
        s = report["columns"].setdefault(column, {})[cond] = score(p)
        text = "undefined" if s["skill"] is None else f"{s['skill']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]"
        print(f"{column:12s} {cond:13s} {text:32s} null {s['best_null']:10s} rmse {s['rmse_model']:.3f} / {s['rmse_null']:.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
