#!/usr/bin/env python3
"""Does a command on one count move the other? Protocol v4, section 1. Read-only, zero GPU.

Stored v2.1 excite runs (random commands), rewritten replies only. Slope of the log change in
words, sentences and words per sentence on log(command / current reading); bootstrap over prompts.
"""
from __future__ import annotations

import argparse
import collections
import json

import numpy as np
from ifbench import instructions_util as U

import common as C

COLUMNS = ("ifbench_WC", "ifeval_WC", "ifbench_NS", "ifeval_NS", "collie_Para")


def slopes(a: np.ndarray) -> np.ndarray:
    x = a[:, 0] - a[:, 0].mean()
    return x @ a[:, 1:] / (x @ x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    runs: dict = {c: collections.defaultdict(dict) for c in COLUMNS}
    for s in range(3):
        for r in map(json.loads, (C.run_dir(C.OUT_ROOT, args.tag, "excite", s) / "rows.jsonl").open()):
            if r["column"] in runs:
                runs[r["column"]][r["item_id"], s][r["turn"]] = r
    rng = np.random.default_rng(0)
    for col, trajectories in runs.items():
        by = collections.defaultdict(list)
        for (item, _), t in trajectories.items():
            f = {k: (U.count_words(r["text"]), U.count_sentences(r["text"])) for k, r in t.items()}
            for k in range(1, max(t)):
                (w, n), (w1, n1) = f[k], f[k + 1]
                if t[k]["text"] != t[k + 1]["text"] and min(w, n, w1, n1) > 0:
                    dw, dn = np.log(w1 / w), np.log(n1 / n)
                    by[item].append((np.log(max(t[k + 1]["command"], 1) / max(t[k]["y"], 1)), dw, dn, dw - dn))
        g = [np.array(v) for v in by.values()]
        boot = [slopes(np.concatenate([g[i] for i in rng.integers(len(g), size=len(g))])) for _ in range(500)]
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        print(col, f"{len(g)} prompts, {sum(map(len, g))} rewrites", " ".join(
            f"{n} {e:+.2f} [{a:+.2f}, {b:+.2f}]" for n, e, a, b in
            zip(("words", "sentences", "words/sentence"), slopes(np.concatenate(g)), lo, hi)))


if __name__ == "__main__":
    main()
