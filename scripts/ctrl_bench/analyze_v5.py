#!/usr/bin/env python3
"""Protocol v5 table and gate: official pass rate of the delivered reply, averaged per prompt over seeds (and models), paired bootstrap."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

import numpy as np

import common as C
from run_v5 import ARMS, fit

CLOSED = ARMS[1:]
PAIRS = [("channel", "fixed_target"), ("channel", "wide"), ("channel", "longer"), ("channel", "ratio"), ("channel", "narrow"), ("narrow", "fixed_target"),
         ("wide", "narrow"), ("longer", "fixed_target"), ("ratio", "fixed_target")]
GATE = PAIRS[:4]


def ci(x: np.ndarray, rng) -> list[float]:
    return np.percentile(x[rng.integers(len(x), size=(2000, len(x)))].mean(1), [2.5, 97.5]).tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--tags", nargs="+", default=["qwen3_4b", "qwen3_8b"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if len(set(args.seeds)) < 3:
        ap.error("three different seeds are the least that can be reported")
    rng, hit, report = np.random.default_rng(0), {}, {"split": args.split, "arms": {}, "pairs": {}, "operator": {}}
    ids = sorted(it["item_id"] for it in C.load_items(C.REPO / "datasets/ctrl_bench/v5_unique/items.jsonl", None, None) if it["split"] == args.split)

    def load(tag, arm, seed):
        return [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, tag, arm, seed) / "rows.jsonl").open()]
    for m in args.tags:
        excite = [{**r, "item_id": f"{r['item_id']}/{s}", "prompt": r["item_id"]} for s in args.seeds for r in load(f"v5_{m}", "excite", s)]
        by = collections.defaultdict(list)
        for r in excite:
            by[r["prompt"]].append(r)
        g = list(by.values())
        point = fit(excite)["theta"][4:6, 0]
        boot = np.array([fit([{**r, "item_id": f"{r['item_id']}#{j}"} for j, k in enumerate(rng.integers(len(g), size=len(g))) for r in g[k]])["theta"][4:6, 0]
                         for _ in range(200)])
        report["operator"][m] = {n: {"effect": float(e), "ci95": np.percentile(b, [2.5, 97.5]).tolist()} for n, e, b in
                                 zip(("unique", "words", "words - unique"), [*point, point[1] - point[0]], [*boot.T, boot[:, 1] - boot[:, 0]])}
        print(m, "effect on log unique words:", *[f"{n} {v['effect']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" for n, v in report["operator"][m].items()])
        for a in CLOSED:
            per, info = [], []
            for s in args.seeds:
                rows = load(f"v5{args.split}_{m}", a, s)
                d = {r["item_id"]: r for r in rows if r["delivered"]}
                if sorted(d) != ids:
                    raise ValueError(f"{m} {a} seed {s} does not cover the {args.split} prompts")
                later = [r for r in rows if r["turn"] > 1]
                text = {(r["item_id"], r["turn"]): r["text"] for r in rows}
                text_y = {(r["item_id"], r["turn"]): r["y"] for r in rows}
                per.append([float(d[i]["passed"]) for i in ids])
                info.append([len(rows) / len(ids), sum(r["n_tokens"] for r in rows) / len(ids), np.mean([r["cap_hit"] for r in rows]),
                             np.median([r["y"][1] for r in d.values()]), np.mean([text[r["item_id"], r["turn"] - 1] == r["text"] for r in later]),
                             np.mean([r["channel"] == 1 for r in later]),
                             np.mean([r["command"] >= 3.9 * max(text_y[r["item_id"], r["turn"] - 1][r["channel"]], 1) for r in later])])
                if a == "fixed_target":
                    hit.setdefault((m, "first_reply"), []).append([float(r["passed"]) for r in sorted(rows, key=lambda r: r["item_id"]) if r["turn"] == 1])
            hit[m, a] = per
            names = ("replies", "tokens", "cap_hit", "median_words", "verbatim", "words_channel", "at_4x")
            report["arms"][f"{m}/{a}"] = dict(zip(names, np.mean(info, 0).tolist()))
        for a in ("first_reply", *CLOSED):
            v = report["arms"].setdefault(f"{m}/{a}", {})
            v["per_seed"] = np.mean(hit[m, a], 1).tolist()
            v["mean"], v["sd"] = float(np.mean(v["per_seed"])), float(np.std(v["per_seed"], ddof=1))
            print(f"{m} {a:13s} {v['mean']:.3f} ± {v['sd']:.3f}", *[f"{k} {v[k]:.2f}" for k in v if k not in ("per_seed", "mean", "sd")])
    ok = True
    for a, b in PAIRS:
        d = {m: np.mean(hit[m, a], 0) - np.mean(hit[m, b], 0) for m in args.tags}
        d["pooled"] = np.mean([d[m] for m in args.tags], 0)
        out = report["pairs"][f"{a} - {b}"] = {k: {"diff": float(x.mean()), "ci95": ci(x, rng)} for k, x in d.items()}
        print(f"{a} - {b}:", *[f"{k} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in out.items()])
        if (a, b) in GATE:
            ok &= out["pooled"]["ci95"][0] > 0 and all(out[m]["diff"] > 0 for m in args.tags)
    report["gate_passed"] = bool(ok)
    print("GATE (development split only)", "PASSED" if ok else "NOT PASSED")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
