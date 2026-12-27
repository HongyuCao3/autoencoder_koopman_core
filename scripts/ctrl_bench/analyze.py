#!/usr/bin/env python3
"""ctrl_bench tables: final-turn official pass rate, averaged over the 11 columns.

Differences are paired by item and averaged over seeds; the bootstrap resamples
prompts (prompt_key) within each column. Reads outputs only.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

import common as C

PAIRS = [("kompas", "base"), ("kompas", "fixed_target"), ("kompas", "calibrated"), ("kompas", "greedy_h1"),
         ("fixed_target", "base"), ("calibrated", "base"), ("calibrated", "fixed_target"),
         ("greedy_h1", "calibrated"), ("kompas", "tmpc"), ("kompas", "tmpc5"), ("tmpc", "base"),
         ("kompas", "re_control"), ("re_control", "base")]
ARMS = ("base", "fixed_target", "random", "calibrated", "greedy_h1", "kompas", "tmpc", "tmpc5", "re_control")


def load(tag: str, arm: str, seed: int) -> tuple[dict[str, dict], float]:
    rows = [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, tag, arm, seed) / "rows.jsonl").open()]
    last = max(r["turn"] for r in rows)
    return {r["item_id"]: r for r in rows if r["turn"] == last}, float(np.mean([r["cap_hit"] for r in rows]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()
    data, caps = {}, {}
    for a in ARMS:
        for s in args.seeds:
            data[a, s], caps[a, s] = load(args.tag, a, s)
    ids = sorted(data["base", args.seeds[0]])
    assert all(sorted(d) == ids for d in data.values()), "arms or seeds cover different items"
    ref = data["base", args.seeds[0]]
    columns = sorted({ref[i]["column"] for i in ids})
    where = {c: np.array([k for k, i in enumerate(ids) if ref[i]["column"] == c]) for c in columns}
    hit = {k: np.array([d[i]["passed"] for i in ids], float) for k, d in data.items()}

    def avg(x):
        return float(np.mean([x[where[c]].mean() for c in columns]))
    report = {"tag": args.tag, "seeds": args.seeds, "n_items": len(ids), "arms": {}, "pairs": {}}
    for a in ARMS:
        per = [avg(hit[a, s]) for s in args.seeds]
        mean = np.mean([hit[a, s] for s in args.seeds], 0)
        report["arms"][a] = {"avg": float(np.mean(per)), "sd": float(np.std(per, ddof=1)) if len(per) > 1 else None,
                             "per_seed": per, "cap_hit": [caps[a, s] for s in args.seeds],
                             "columns": {c: float(mean[where[c]].mean()) for c in columns}}
    rng = np.random.default_rng(0)
    weights = []  # prompt-cluster counts per column, shared by every pair
    for c in columns:
        _, g = np.unique([ref[ids[k]]["prompt_key"] for k in where[c]], return_inverse=True)
        n = g.max() + 1
        w = rng.multinomial(n, np.full(n, 1 / n), size=args.draws)[:, g].astype(float)
        weights.append(w / w.sum(1, keepdims=True))
    for a, b in PAIRS:
        d = np.mean([hit[a, s] - hit[b, s] for s in args.seeds], 0)
        draws = {c: w @ d[where[c]] for c, w in zip(columns, weights)}
        boot = np.mean(list(draws.values()), 0)
        report["pairs"][f"{a} - {b}"] = {"diff": avg(d), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                                         "per_seed": [avg(hit[a, s] - hit[b, s]) for s in args.seeds],
                                         "benchmarks": {}}
        for bench in sorted({c.split("_")[0] for c in columns}):
            mine = [c for c in columns if c.startswith(bench + "_")]
            report["pairs"][f"{a} - {b}"]["benchmarks"][bench] = {
                "diff": float(np.mean([d[where[c]].mean() for c in mine])),
                "ci95": np.percentile(np.mean([draws[c] for c in mine], 0), [2.5, 97.5]).tolist()}
    for a, v in report["arms"].items():
        print(f"{a:13s} {v['avg']:.3f} ± {v['sd'] or 0:.3f}  {np.round(v['per_seed'], 3)}  cap {np.round(v['cap_hit'], 3)}")
    for k, v in report["pairs"].items():
        print(f"{k:26s} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  {np.round(v['per_seed'], 3)}")
        if k.startswith("kompas"):
            print("    " + "  ".join(f"{n} {x['diff']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
                                     for n, x in v["benchmarks"].items()))
    print("columns", *ARMS)
    for c in columns:
        print(f"{c:13s}", *[f"{report['arms'][a]['columns'][c]:.3f}" for a in ARMS])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
