#!/usr/bin/env python3
"""Readings W-1 to W-4 of docs/experiments/wording_ablation_plan.md for one model. Prompt bootstrap, seeds pooled.

    W-1  copy drop from another number minus twice the drop from another wording, 95% CI above 0
    W-2  the same without the factor two
    W-3  in-range rate: other number (W0) minus same number reworded, CI above 0
    W-4  in-range rate: other number (W0) minus same number with "do not return ... unchanged", CI above 0
Self-check: the same number in W0 must copy within 0.10 of the stored turn 3, or nothing is judged.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

import common as C
from run_wording import CONDITIONS

N_BOOT, MAX_SHIFT = 2000, 0.10
METRICS = ("copied", "copied_loose", "kept", "in_range", "passed", "cap_hit")
REWORDED = ("W1", "W2", "W3")


def table(rows: list[dict]) -> dict:
    keys = sorted({(r["seed"], r["item_id"]) for r in rows})
    at, col = {k: i for i, k in enumerate(keys)}, {c: j for j, c in enumerate(CONDITIONS)}
    X = {m: np.full((len(keys), len(CONDITIONS)), np.nan) for m in METRICS}
    done, info = np.zeros((len(keys), len(CONDITIONS)), int), [None] * len(keys)
    for r in rows:
        i, j = at[r["seed"], r["item_id"]], col[r["number"], r["wording"]]
        done[i, j] += 1
        info[i] = r
        for m in METRICS:
            X[m][i, j] = np.nan if r[m] is None else r[m]
    if (done != 1).any():
        raise ValueError("a conversation lacks a condition or has it twice")
    return {"X": X, "seed": np.array([k[0] for k in keys]), "prompt": np.array([r["prompt_key"] for r in info]),
            "previous_was_copy": np.array([r["previous_was_copy"] for r in info]),
            "stored_copied": np.array([r["stored_copied"] for r in info], float)}


def statistics(T: dict, W: np.ndarray) -> dict[str, np.ndarray]:
    """W: (draws, conversations) weights; every value has one entry per draw."""
    def mean(v):
        ok = ~np.isnan(v)
        return (W[:, ok] @ v[ok]) / W[:, ok].sum(1)
    out = {}
    for m, V in T["X"].items():
        for j, (n, w) in enumerate(CONDITIONS):
            out[f"{m} {n} {w}"] = mean(V[:, j])
        for n in ("same", "other"):
            out[f"{m} {n} reworded"] = np.mean([out[f"{m} {n} {w}"] for w in REWORDED], 0)
    c, h = (lambda k: out["copied " + k]), (lambda k: out["in_range " + k])
    out["drop from the number"] = c("same W0") - c("other W0")
    out["drop from the wording"] = c("same W0") - c("same reworded")
    out["drop from the no-copy sentence"] = c("same W0") - c("same nocopy")
    out["wording drop once the number changed"] = c("other W0") - c("other reworded")
    out["W-1"] = out["drop from the number"] - 2 * out["drop from the wording"]
    out["W-2"] = out["drop from the number"] - out["drop from the wording"]
    out["W-3"], out["W-4"] = h("other W0") - h("same reworded"), h("other W0") - h("same nocopy")
    out["passed: W-3 contrast"] = out["passed other W0"] - out["passed same reworded"]
    out["passed: W-4 contrast"] = out["passed other W0"] - out["passed same nocopy"]
    for w in REWORDED:  # post hoc, asked after W-1 to W-4 were seen; not a reading
        for m in ("in_range", "passed"):
            out[f"post hoc {m}: other W0 - same {w}"] = out[f"{m} other W0"] - out[f"{m} same {w}"]
    out["stored copy rate"] = mean(T["stored_copied"])
    out["self-check"] = c("same W0") - out["stored copy rate"]
    return out


def subset(T: dict, keep: np.ndarray) -> dict:
    return {k: {m: V[keep] for m, V in v.items()} if k == "X" else v[keep] for k, v in T.items()}


def plain(T: dict, keep: np.ndarray) -> dict[str, float]:
    return {k: float(v[0]) for k, v in statistics(subset(T, keep), np.ones((1, int(keep.sum())))).items()}


def analyse(rows: list[dict]) -> dict:
    T = table(rows)
    n = len(T["seed"])
    u, g = np.unique(T["prompt"], return_inverse=True)
    draws = np.random.default_rng(0).multinomial(len(u), np.full(len(u), 1 / len(u)), N_BOOT)[:, g].astype(float)
    point, boot = statistics(T, np.ones((1, n))), statistics(T, draws)
    seeds = [plain(T, T["seed"] == s) for s in np.unique(T["seed"])]
    num = {k: {"value": float(v[0]), "ci95": np.nanpercentile(boot[k], [2.5, 97.5]).tolist(), "per_seed": [s[k] for s in seeds]}
           for k, v in point.items()}
    valid = abs(num["self-check"]["value"]) <= MAX_SHIFT
    strata = {str(b): {k: v for k, v in plain(T, T["previous_was_copy"] == b).items() if k.startswith(("copied ", "in_range ", "drop"))}
              for b in (False, True) if (T["previous_was_copy"] == b).any()}
    return {"n_conversations": n, "n_prompts": len(u), "self_check_ok": valid, "numbers": num, "by_previous_was_copy": strata,
            "holds": {k: num[k]["ci95"][0] > 0 for k in ("W-1", "W-2", "W-3", "W-4")} if valid else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    dirs = [C.run_dir(C.OUT_ROOT, "v3_" + a.tag, "wording", s) for s in range(3)]
    r = analyse([json.loads(x) for d in dirs for x in (d / "rows.jsonl").open()])
    r["sources"] = [json.loads((d / "run_config.json").read_text())["provenance"] for d in dirs]
    print(a.tag, r["n_conversations"], "conversations,", r["n_prompts"], "prompts")
    for k, v in r["numbers"].items():
        s = np.array(v["per_seed"])
        print(f"{k:40s} {v['value']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  seeds {s.mean():+.3f} ± {s.std(ddof=1):.3f}")
    print("self-check ok:", r["self_check_ok"], "| holds:", r["holds"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as fh:
        json.dump(r, fh, indent=1)


if __name__ == "__main__":
    main()
