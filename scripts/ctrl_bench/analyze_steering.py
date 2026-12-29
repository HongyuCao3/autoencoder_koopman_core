#!/usr/bin/env python3
"""A3 report: does the copy direction move p and leave the rewriting branch alone? (gate: activation plan, section 5)

p       copy rate over all three requests. Gate: (copy+ minus copy-) minus (random+ minus random-), 95% CI above 0.
B       from the lower / higher pair of one conversation: (reading difference) / (request difference), both replies
        rewritten. Primary: conversations whose pair is rewritten both with and without the push, so the prompts are the
        same; the relative change of B must have its 95% CI inside +/-20% for copy+ and for copy-.
Also reported, no gate: B on every rewritten reply, the level of rewrites, broken replies, and whether the response of
all replies, copies included, equals (1 - p) B as the operator says. Bootstrap over prompts, seeds pooled.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

import common as C

LIMIT, N_BOOT, MAX_READING = 0.20, 2000, 3.0
NAMES = ("none", "copy+", "copy-", "random+", "random-")


def table(rows: list[dict]) -> dict[str, np.ndarray]:
    """Arrays of shape (conversation, condition[, request]); readings are relative to the current one."""
    keys = sorted({(r["seed"], r["item_id"]) for r in rows})
    at = {k: i for i, k in enumerate(keys)}
    req = ("repeat", "lower", "higher")
    out = {n: np.full((len(keys), len(NAMES), 3), np.nan) for n in ("copied", "reading", "asked", "broken")}
    prompt = [""] * len(keys)
    for r in rows:
        ix = at[r["seed"], r["item_id"]], NAMES.index(r["condition"]), req.index(r["request"])
        assert np.isnan(out["copied"][ix]), "duplicate row"
        out["copied"][ix], out["reading"][ix], out["asked"][ix] = r["copied"], r["y_next"] / r["y"], r["c"] / r["y"]
        out["broken"][ix] = r["cap_hit"] or r["repetitive"] or not r["text"]
        prompt[ix[0]] = r["prompt_key"]
    assert not np.isnan(out["copied"]).any(), "a conversation lacks some condition"
    return {**out, "prompt": np.array(prompt), "seed": np.array([k[0] for k in keys])}


def statistics(T: dict, w: np.ndarray) -> dict[str, float]:
    """Every reported number under conversation weights w."""
    cop, y, c = T["copied"], T["reading"], T["asked"]
    mean = lambda v, m: float((w * m) @ np.where(m, v, 0) / (w @ m)) if w @ m > 0 else np.nan
    whole = np.ones(len(w), bool)
    out = {}
    ok = (cop[:, :, 1:] == 0).all(2) & (y[:, :, 1:] <= MAX_READING).all(2)
    dy, dc = y[:, :, 2] - y[:, :, 1], c[:, :, 2] - c[:, :, 1]
    slope = lambda i, m: mean(dy[:, i], m) / mean(dc[:, i], m)
    single = (cop == 0) & (y <= MAX_READING)
    for i, n in enumerate(NAMES):
        out[f"p {n}"] = mean(cop[:, i].mean(1), whole)
        out[f"p repeat {n}"], out[f"p changed {n}"] = mean(cop[:, i, 0], whole), mean(cop[:, i, 1:].mean(1), whole)
        out[f"broken {n}"] = mean(T["broken"][:, i].mean(1), whole)
        out[f"B {n}"] = slope(i, ok[:, i])
        lo, hi = single[:, i, 1], single[:, i, 2]
        out[f"B all rewrites {n}"] = ((mean(y[:, i, 2], hi) - mean(y[:, i, 1], lo)) / (mean(c[:, i, 2], hi) - mean(c[:, i, 1], lo)))
        out[f"level {n}"] = mean((y[:, i, 1] + y[:, i, 2]) / 2, ok[:, i])
        fine = (y[:, i, 1:] <= MAX_READING).all(1)
        out[f"response {n}"] = slope(i, fine)
        if i:
            both = ok[:, i] & ok[:, 0]
            b0 = slope(0, both)
            out[f"relative change of B {n}"] = slope(i, both) / b0 - 1
            out[f"relative change of B, all rewrites {n}"] = out[f"B all rewrites {n}"] / out["B all rewrites none"] - 1
            out[f"level change {n}"] = mean((y[:, i, 1:] - y[:, 0, 1:]).mean(1), both)
            out[f"response minus (1-p)B {n}"] = out[f"response {n}"] - (1 - out[f"p changed {n}"]) * out["B none"]
    for part in ("", "repeat ", "changed "):
        a, b = (out[f"p {part}{d}+"] - out[f"p {part}{d}-"] for d in ("copy", "random"))
        out[f"p {part}copy direction"], out[f"p {part}random direction"], out[f"p {part}copy minus random"] = a, b, a - b
    return out


def analyse(rows: list[dict]) -> dict:
    T = table(rows)
    u, g = np.unique(T["prompt"], return_inverse=True)
    rng = np.random.default_rng(0)
    point = statistics(T, np.ones(len(g)))
    draws = [statistics(T, rng.multinomial(len(u), np.full(len(u), 1 / len(u)))[g].astype(float)) for _ in range(N_BOOT)]
    seeds = [statistics(T, (T["seed"] == s).astype(float)) for s in sorted(set(T["seed"]))]
    out = {k: {"value": v, "ci95": np.nanpercentile([d[k] for d in draws], [2.5, 97.5]).tolist(),
               "per_seed": [s[k] for s in seeds]} for k, v in point.items()}
    good = (T["copied"][:, :, 1:] == 0).all(2) & (T["reading"][:, :, 1:] <= MAX_READING).all(2)
    pairs = {n: int((good[:, i] & good[:, 0]).sum()) for i, n in enumerate(NAMES)}
    ci = [out[f"relative change of B {n}"]["ci95"] for n in ("copy+", "copy-")]
    gate = {"p moves more than random": out["p copy minus random"]["ci95"][0] > 0,
            "B within 20%": all(-LIMIT < lo and hi < LIMIT for lo, hi in ci),
            "B shown to leave 20%": any(hi < -LIMIT or lo > LIMIT for lo, hi in ci)}
    return {"n_conversations": len(g), "n_prompts": len(u), "matched_pairs": pairs, "numbers": out, "gate": gate}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    dirs = [C.run_dir(C.OUT_ROOT, args.tag, "steer", s) for s in range(3)]
    r = analyse([json.loads(x) for d in dirs for x in (d / "rows.jsonl").open()])
    r["selection"] = json.loads((C.run_dir(C.OUT_ROOT, args.tag, "steer_select", 0) / "selection.json").read_text())
    r["sources"] = [json.loads((d / "run_config.json").read_text())["provenance"]["git_sha"] for d in dirs]
    print(args.tag, "selection", r["selection"], "\npairs", r["matched_pairs"], "conversations", r["n_conversations"], "prompts", r["n_prompts"])
    for k, v in r["numbers"].items():
        print(f"{k:48s} {v['value']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  seeds {np.round(v['per_seed'], 3)}")
    print(r["gate"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fh:
        json.dump(r, fh, indent=1)


if __name__ == "__main__":
    main()
