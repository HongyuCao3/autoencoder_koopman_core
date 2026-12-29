#!/usr/bin/env python3
"""Data of the method figure: one stalled conversation, its fitted copy-rewrite model, and the fitting replies.

Zero GPU. Reads stored runs only; writes paper/figs/method_example.json. Run from the repository root with the
ctrl_bench environment (see scripts/ctrl_bench). The conversation was picked for clarity: Qwen3-4B, seed 0, a word
limit, where restating returned a copy and the chosen number landed in range.
"""
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "scripts/ctrl_bench")
import common as C  # noqa: E402
from run import group_of  # noqa: E402
from run_v3 import prepare_confirm  # noqa: E402

ITEM, TAG, SEED = "ifeval-WC-1880-1", "qwen3_4b", 0


def rows(name):
    return [json.loads(x) for x in (C.OUT_ROOT / name / "rows.jsonl").open()]


def turns(rs):
    t = collections.defaultdict(dict)
    for r in rs:
        t[r["item_id"]][r["turn"]] = r
    return t


items = [i for i in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None) if i["split"] == "eval"]
its, models, _ = prepare_confirm(items, SEED, TAG)
it = next(i for i in its if i["item_id"] == ITEM)
m, s, (lo, hi) = models[0]["switched"][group_of(it)], C.scale(it), it["allowed"]
past = turns(rows(f"ctrl_bench_v3_{TAG}_fixed_target_s{SEED}"))[ITEM]
nxt = {r["number"]: r for r in rows(f"ctrl_bench_v3_{TAG}_wording_s{SEED}") if r["item_id"] == ITEM and r["wording"] == "W0"}
y, y0, target = past[2]["y"], past[1]["y"], C.aim(it)
cand = C.candidates(it)
c = np.array(cand) / s
p = m.p_copy(c, target / s, y / s, past[2]["text"] == past[1]["text"], False)
q = m.p_hit(m.rewrite_mean(y / s, y0 / s, c), (lo - 0.5) / s, np.inf if hi is None else (hi + 0.5) / s)
fit = []
for t in turns(rows(f"ctrl_bench_{TAG}_excite_s{SEED}")).values():
    for k in range(1, 5):
        if t[k]["column"] == it["column"]:
            a, b, r = t[k], t[k + 1], C.scale(t[k])
            fit.append({"asked": (b["command"] - a["y"]) / r, "moved": (b["y"] - a["y"]) / r, "copied": a["text"] == b["text"]})
out = {"item": ITEM, "model": TAG, "seed": SEED, "allowed": [lo, hi], "target": target, "readings": [y0, y], "candidates": cand,
       "p": p.tolist(), "q": q.tolist(), "fit": fit,
       "next": {k: {"command": r["command"], "y": r["y"], "copied": r["copied"], "in_range": r["in_range"], "passed": r["passed"]}
                for k, r in nxt.items()}, "prompt": it["messages"][-1]["content"]}
pathlib.Path("paper/figs/method_example.json").write_text(json.dumps(out, indent=1))
print({k: v for k, v in out.items() if k != "fit"}, len(fit), sum(f["copied"] for f in fit))
