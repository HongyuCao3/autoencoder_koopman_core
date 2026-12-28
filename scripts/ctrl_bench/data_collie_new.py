#!/usr/bin/env python3
"""The COLLIE prompts that ctrl_bench v1 left out, as an extra eval set (protocol v3, confirmation stage).

Same filters as data.py: count-target structures, the reference text passes its
own checker, no verbatim repeats. No sampling: every remaining prompt is kept.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

import data as D
from checkers import passed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--collie", type=pathlib.Path, required=True)
    ap.add_argument("--used", type=pathlib.Path, default=D.REPO / "datasets/ctrl_bench/v1/items.jsonl")
    ap.add_argument("--out-dir", type=pathlib.Path, default=D.REPO / "datasets/ctrl_bench/v3_collie_new")
    args = ap.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f"{args.out_dir} exists; refusing to overwrite")
    seen = {json.loads(x)["prompt_key"] for x in args.used.open()}
    items = []
    for name, rows in D.CollieUnpickler(args.collie.open("rb")).load().items():
        cid = name.split("_")[1]
        if cid not in D.COLLIE_COLUMNS:
            continue
        column, unit = D.COLLIE_COLUMNS[cid]
        for i, r in enumerate(rows):
            targets = r["targets"]
            n = targets[0] if isinstance(targets, list) else targets
            it = D.item("collie", column, unit, cid, {"targets": targets}, [{"role": "user", "content": r["prompt"]}],
                        (n, None if cid in D.COLLIE_AT_LEAST else n), f"{name}-{i}")
            if it["prompt_key"] not in seen and passed(it, r["example"]):
                seen.add(it["prompt_key"])
                items.append({**it, "split": "eval"})
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "items.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    counts = collections.Counter(f"{it['column']} / {it['unit']} / {it['constraint_id']}" for it in items)
    (args.out_dir / "manifest.json").write_text(json.dumps({
        "n_items": len(items), "counts": dict(sorted(counts.items())),
        "source_sha256": {args.collie.name: hashlib.sha256(args.collie.read_bytes()).hexdigest()}}, indent=2) + "\n")
    print(len(items), dict(counts))


if __name__ == "__main__":
    main()
