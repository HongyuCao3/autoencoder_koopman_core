#!/usr/bin/env python3
"""Protocol v4 tables. Primary metric: both official checkers pass on the delivered reply, two columns weighted
equally, prompt-paired bootstrap. Each constraint alone and thirds of `pull` are reported, not judged."""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

import common as C
from run_v4 import CLOSED, ITEMS

PAIRS = [("joint", "fixed_target"), ("joint", "decoupled"), ("joint", "kompas2"), ("joint", "dither"),
         ("decoupled", "fixed_target"), ("kompas2", "fixed_target"), ("dither", "fixed_target"), ("joint", "tmpc5")]
GATE = PAIRS[:2]
METRICS = {"both": lambda r: r["passed"], "words": lambda r: r["passed_each"][0], "second": lambda r: r["passed_each"][1]}


def load(tag: str, arm: str, seed: int) -> list[dict]:
    return [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, tag, arm, seed) / "rows.jsonl").open()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="for example v4dev_qwen3_4b")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tmpc5", action="store_true")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if len(set(args.seeds)) < 3:
        ap.error("three different seeds are the least that can be reported")
    arms = [*CLOSED, *(["tmpc5"] if args.tmpc5 else [])]
    items = {it["item_id"]: it for it in C.load_items(ITEMS, None, None)}
    shown, cost = {}, {}
    for a in arms:
        for s in args.seeds:
            rows = load(args.tag, a, s)
            shown[a, s] = {r["item_id"]: r for r in rows if r["delivered"]}
            cost[a, s] = [float(np.mean([r["cap_hit"] for r in rows])),
                          sum(r.get("n_generations", 1) for r in rows) / len(shown[a, s]),
                          sum(r.get("generation_tokens", r["n_tokens"]) + r.get("aux_tokens", 0) for r in rows) / len(shown[a, s])]
            if a == "fixed_target":
                shown["first_reply", s] = {r["item_id"]: r for r in rows if r["turn"] == 1}
                one = shown["first_reply", s].values()
                cost["first_reply", s] = [float(np.mean([r["cap_hit"] for r in one])), 1.0, float(np.mean([r["n_tokens"] for r in one]))]
    arms = ["first_reply", *arms]
    ids = sorted(shown[arms[0], args.seeds[0]])
    if any(sorted(d) != ids for d in shown.values()):
        raise ValueError("arms or seeds cover different prompts")
    column = np.array([items[i]["column"] for i in ids])
    pull, third = np.array([items[i]["pull"] for i in ids]), np.zeros(len(ids), int)
    for c in np.unique(column):
        third[column == c] = np.searchsorted(np.quantile(pull[column == c], [1 / 3, 2 / 3]), pull[column == c])
    rng, report = np.random.default_rng(0), {"tag": args.tag, "seeds": args.seeds, "n_items": len(ids), "arms": {}, "pairs": {}}

    def summary(d: np.ndarray, keep: np.ndarray) -> dict:
        groups = [d[keep & (column == c)] for c in np.unique(column)]
        boot = np.mean([g[rng.integers(len(g), size=(2000, len(g)))].mean(1) for g in groups], 0)
        return {"diff": float(np.mean([g.mean() for g in groups])), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}

    everything = np.ones(len(ids), bool)
    hit = {m: {k: np.array([f(d[i]) for i in ids], float) for k, d in shown.items()} for m, f in METRICS.items()}
    for a in arms:
        v = report["arms"][a] = {}
        for m in METRICS:
            per = [float(np.mean([hit[m][a, s][column == c].mean() for c in np.unique(column)])) for s in args.seeds]
            v[m] = {"mean": float(np.mean(per)), "sd": float(np.std(per, ddof=1)), "per_seed": per,
                    "columns": {c: float(np.mean([hit[m][a, s][column == c].mean() for s in args.seeds])) for c in np.unique(column)}}
        v["cap_hit"], v["replies_per_item"], v["tokens_per_item"] = np.mean([cost[a, s] for s in args.seeds], 0).tolist()
        print(f"{a:13s}", *[f"{m} {v[m]['mean']:.3f} ± {v[m]['sd']:.3f}" for m in METRICS],
              f"replies {v['replies_per_item']:.2f} tokens {v['tokens_per_item']:.0f} cap {v['cap_hit']:.3f}")
    for a, b in PAIRS:
        if a not in arms or b not in arms:
            continue
        d = {m: np.mean([hit[m][a, s] - hit[m][b, s] for s in args.seeds], 0) for m in METRICS}
        out = report["pairs"][f"{a} - {b}"] = {m: summary(d[m], everything) for m in METRICS}
        out["both_by_column"] = {c: float(d["both"][column == c].mean()) for c in np.unique(column)}
        out["both_by_pull"] = [summary(d["both"], third == k) for k in range(3)]
        print(f"{a} - {b}:", *[f"{m} {out[m]['diff']:+.3f} [{out[m]['ci95'][0]:+.3f}, {out[m]['ci95'][1]:+.3f}]" for m in METRICS],
              "by pull", *[f"{x['diff']:+.3f}" for x in out["both_by_pull"]])
    report["gate_passed"] = all(report["pairs"][f"{a} - {b}"]["both"]["ci95"][0] > 0 for a, b in GATE)
    print("GATE (development split only)", "PASSED" if report["gate_passed"] else "NOT PASSED")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
