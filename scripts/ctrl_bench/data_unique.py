#!/usr/bin/env python3
"""Build datasets/ctrl_bench/v5_unique: the v4 first-turn prompts with one official limit, "at least N unique words".

N follows IFBench's own rule (uniform on 100..500). The v4 fit and dev prompts are reshuffled into
100 fit / 200 dev; the v4 eval prompts, never run, stay eval. Protocol v5, section 2."""
from __future__ import annotations

import hashlib
import json

import numpy as np

import common as C
from data_pairs import UNIQUE, describe, part

SEED, N_FIT = 20261229, 100
SOURCE = C.REPO / "datasets/ctrl_bench/v4_pairs/items.jsonl"
OUT = C.REPO / "datasets/ctrl_bench/v5_unique"


def build(old: list[dict]) -> list[dict]:
    rng = np.random.default_rng(SEED)
    seen = [it["item_id"] for it in old if it["split"] != "eval"]
    fit = {seen[k] for k in rng.permutation(len(seen))[:N_FIT]}
    out = []
    for it in old:
        p = part(UNIQUE, "unique word", {"N": int(rng.integers(100, 501))})
        split = "eval" if it["split"] == "eval" else "fit" if it["item_id"] in fit else "dev"
        out.append({**p, "item_id": it["item_id"].replace("pairs-", "unique-"), "prompt_key": it["prompt_key"], "column": "unique_UW",
                    "split": split, "messages": [*it["messages"][:2], {"role": "user", "content": "Rewrite your response. " + describe(p)}]})
    return out


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"{OUT} exists; refusing to overwrite")
    items = build([json.loads(x) for x in SOURCE.open()])
    OUT.mkdir(parents=True)
    (OUT / "items.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    counts = {s: sum(it["split"] == s for it in items) for s in ("fit", "dev", "eval")}
    (OUT / "manifest.json").write_text(json.dumps({"seed": SEED, "n_items": len(items), "counts": counts,
                                                   "source_sha256": {"v4_pairs/items.jsonl": hashlib.sha256(SOURCE.read_bytes()).hexdigest()}}, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
