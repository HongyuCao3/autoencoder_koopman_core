#!/usr/bin/env python3
"""Protocol v3 tables: official pass rate of the delivered reply, 11 columns weighted equally, and the gate."""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

import common as C
from run_v3 import ARMS as V3_ARMS, gap

PAIRS = [("switch_enum", "fixed_target"), ("switch_enum", "dither"), ("switch_enum", "kompas"),
         ("switch_enum", "switch_h1"), ("switch_enum", "linear_enum"), ("switch_h1", "dither"),
         ("linear_enum", "kompas"), ("kompas", "fixed_target"), ("dither", "fixed_target"),
         ("switch_enum", "first_reply"), ("switch_enum", "tmpc"), ("switch_enum", "tmpc5"), ("switch_enum", "re_control")]
GATE = PAIRS[:2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--stored-tag", default=None, help="also load tmpc, tmpc5 and re_control of this v2.1 tag")
    ap.add_argument("--columns", nargs="+", default=None)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    shown, turns, copies, caps = {}, {}, {}, {}
    items = {it["item_id"]: it for it in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None)}
    stored = ("tmpc", "tmpc5", "re_control") if args.stored_tag else ()
    ARMS = ("first_reply", *V3_ARMS, *stored)
    for a in stored:
        for s in args.seeds:
            rows = [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, args.stored_tag, a, s) / "rows.jsonl").open()]
            shown[a, s] = {r["item_id"]: {**r, "gap": gap(items[r["item_id"]], r["y"])} for r in rows}
            turns[a, s], copies[a, s] = float(np.mean([r.get("n_generations", 1) for r in rows])), 0.0
            caps[a, s] = float(np.mean([r["cap_hit"] for r in rows]))
    for a in V3_ARMS:
        for s in args.seeds:
            rows = [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, args.tag, a, s) / "rows.jsonl").open()]
            shown[a, s] = {r["item_id"]: r for r in rows if r["delivered"]}
            text = {(r["item_id"], r["turn"]): r["text"] for r in rows}
            later = [text[i, t] == text[i, t - 1] for i, t in text if t > 1]
            turns[a, s], copies[a, s] = len(rows) / len(shown[a, s]), float(np.mean(later))
            caps[a, s] = float(np.mean([r["cap_hit"] for r in rows]))
            if a == "switch_enum":
                one = [r for r in rows if r["turn"] == 1]
                shown["first_reply", s] = {r["item_id"]: r for r in one}
                turns["first_reply", s], copies["first_reply", s] = 1.0, 0.0
                caps["first_reply", s] = float(np.mean([r["cap_hit"] for r in one]))
    if args.columns:
        shown = {k: {i: r for i, r in d.items() if r["column"] in args.columns} for k, d in shown.items()}
    ref = shown[ARMS[0], args.seeds[0]]
    ids = sorted(ref)
    assert all(sorted(d) == ids for d in shown.values()), "arms or seeds cover different items"
    columns = sorted({ref[i]["column"] for i in ids})
    where = {c: np.array([k for k, i in enumerate(ids) if ref[i]["column"] == c]) for c in columns}
    rng, weights = np.random.default_rng(0), {}
    for c in columns:
        _, g = np.unique([ref[ids[k]]["prompt_key"] for k in where[c]], return_inverse=True)
        w = rng.multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), size=2000)[:, g].astype(float)
        weights[c] = w / w.sum(1, keepdims=True)
    report = {"tag": args.tag, "seeds": args.seeds, "n_items": len(ids)}
    for metric, f in (("passed", lambda r: r["passed"]), ("count_ok", lambda r: r["gap"] == 0)):
        hit = {k: np.array([f(d[i]) for i in ids], float) for k, d in shown.items()}

        def avg(x):
            return float(np.mean([x[where[c]].mean() for c in columns]))
        out = report[metric] = {"arms": {}, "pairs": {}}
        for a in ARMS:
            per = [avg(hit[a, s]) for s in args.seeds]
            out["arms"][a] = {"mean": float(np.mean(per)), "sd": float(np.std(per, ddof=1)), "per_seed": per,
                              "replies_per_item": float(np.mean([turns[a, s] for s in args.seeds])),
                              "verbatim_share": float(np.mean([copies[a, s] for s in args.seeds])),
                              "cap_hit": float(np.mean([caps[a, s] for s in args.seeds])),
                              "columns": {c: float(np.mean([hit[a, s][where[c]].mean() for s in args.seeds])) for c in columns}}
            v = out["arms"][a]
            print(f"{metric:9s} {a:13s} {v['mean']:.3f} ± {v['sd']:.3f}  replies {v['replies_per_item']:.2f}  "
                  f"verbatim {v['verbatim_share']:.2f}  cap {v['cap_hit']:.3f}")
        for a, b in PAIRS:
            if a not in ARMS or b not in ARMS:
                continue
            d = np.mean([hit[a, s] - hit[b, s] for s in args.seeds], 0)
            ci = np.percentile(np.mean([weights[c] @ d[where[c]] for c in columns], 0), [2.5, 97.5]).tolist()
            out["pairs"][f"{a} - {b}"] = {"diff": avg(d), "ci95": ci}
            print(f"{metric:9s} {a} - {b}: {avg(d):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        for c in columns:
            print(f"{metric:9s} {c:13s}", *[f"{a}={out['arms'][a]['columns'][c]:.3f}" for a in ARMS])
    report["gate_passed"] = all(report["passed"]["pairs"][f"{a} - {b}"]["ci95"][0] > 0 for a, b in GATE)
    print("GATE", "PASSED" if report["gate_passed"] else "NOT PASSED")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
