#!/usr/bin/env python3
"""Build datasets/ctrl_bench/v4_pairs: unused first-turn prompts, each with two official count constraints.

Protocol: docs/experiments/ctrl_bench_protocol_v4.md section 4. Limits come from the
reply that ships with the dataset, never from a controlled model. An item holds two
`parts`, each in the v1 item format, so counting and checking reuse checkers.py.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
from ifbench import instructions_util as U
from ifbench.instructions_registry import INSTRUCTION_DICT

import common as C
from checkers import unique_words
from count_fresh_prompts import norm
from data import allowed_range, reference_of

SEED = 20261228
SPLITS = {"fit": 75, "dev": 75, "eval": 225}  # per column
WORDS, SENTENCES, UNIQUE = "count:word_count_range", "length_constraints:number_sentences", "count:unique_word_count"


def pool(paths: list[pathlib.Path], used: set[str]) -> list[dict]:
    seen, out = set(used), []
    for path in paths:
        for i, r in enumerate(pd.read_parquet(path).itertuples()):
            q, a = r.messages[0]["content"], r.messages[1]["content"]
            if norm(q) in seen:
                continue
            seen.add(norm(q))
            w, s = U.count_words(a), U.count_sentences(a)
            if 80 <= w <= 600 and 4 <= s <= 30 and 8 <= w / s <= 30 and "```" not in a:
                out.append({"source": f"{path.stem}-{i}", "q": q, "a": a, "w": w, "s": s, "u": unique_words(a)})
    return out


def word_range(p: dict, rng) -> dict:
    lo = max(50, round(p["w"] * rng.uniform(0.6, 1.5)))
    return {"min_words": lo, "max_words": lo + int(rng.integers(int(lo * 0.05), int(lo * 0.1) + 1))}


def sentence_limit(p: dict, words: dict, rng) -> tuple[dict, float]:
    mid, own = (words["min_words"] + words["max_words"]) / 2, p["w"] / p["s"]
    n = max(2, round(mid / float(np.clip(own * np.exp(rng.uniform(np.log(0.7), np.log(1.4))), 8, 30))))
    natural = mid / own
    k = {"relation": "at least", "num_sentences": n} if n > natural else {"relation": "less than", "num_sentences": n + 1}
    return k, float(abs(np.log(n / natural)))


def unique_limit(p: dict, words: dict, growth: tuple[float, float, float], rng) -> tuple[dict, float]:
    """growth: log(unique) = a + b log(words) on the fit prompts' shipped replies, and the 95% residual above it."""
    a, b, top = growth
    mid = (words["min_words"] + words["max_words"]) / 2
    natural = p["u"] * (mid / p["w"]) ** b
    n = round(min(natural * rng.uniform(0.9, 1.15), np.exp(a + b * np.log(mid) + top)))
    return {"N": n}, float(np.log(n / natural))


def part(constraint_id: str, unit: str, kwargs: dict) -> dict:
    allowed = allowed_range(constraint_id, kwargs)
    return {"benchmark": "ifbench", "unit": unit, "constraint_id": constraint_id, "kwargs": kwargs,
            "allowed": list(allowed), "reference": reference_of(*allowed)}


def describe(p: dict) -> str:
    return INSTRUCTION_DICT[p["constraint_id"]](p["constraint_id"]).build_description(**p["kwargs"])


def build(rows: list[dict], rng) -> list[dict]:
    need = 2 * sum(SPLITS.values())
    if len(rows) < need:
        raise ValueError(f"{len(rows)} unused prompts, need {need}")
    slots = [(c, s) for c in ("WS", "WU") for s, n in SPLITS.items() for _ in range(n)]
    dealt = [(rows[i], *slot) for i, slot in zip(rng.permutation(len(rows)), slots)]
    fit = [p for p, c, s in dealt if c == "WU" and s == "fit"]
    x, y = np.log([p["w"] for p in fit]), np.log([p["u"] for p in fit])
    b, a = np.polyfit(x, y, 1)
    growth = float(a), float(b), float(np.quantile(y - a - b * x, 0.95))
    items = []
    for p, column, split in dealt:
        words = word_range(p, rng)
        if column == "WS":
            k, pull = sentence_limit(p, words, rng)
            second = part(SENTENCES, "sentence", k)
        else:
            k, pull = unique_limit(p, words, growth, rng)
            second = part(UNIQUE, "unique word", k)
        parts = [part(WORDS, "word", words), second]
        ask = "Rewrite your response. " + " ".join(describe(q) for q in parts)
        items.append({"item_id": f"pairs-{column}-{p['source']}", "column": f"pairs_{column}", "split": split,
                      "prompt_key": hashlib.sha256(p["q"].encode()).hexdigest()[:12], "pull": pull, "parts": parts,
                      "messages": [{"role": "user", "content": p["q"]}, {"role": "assistant", "content": p["a"]},
                                   {"role": "user", "content": ask}]})
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=pathlib.Path, default=C.REPO / "datasets/ctrl_bench/v4_pairs")
    args = ap.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f"{args.out_dir} exists; refusing to overwrite")
    sources = [C.EXTERNAL / f"ctrl_bench_raw/{n}_constraints.parquet" for n in ("ifbench", "ifeval")]
    used = {norm(json.loads(x)["messages"][0]["content"]) for f in ("v1", "v3_collie_new")
            for x in (C.REPO / f"datasets/ctrl_bench/{f}/items.jsonl").open()}
    rows = pool(sources, used)
    items = build(rows, np.random.default_rng(SEED))
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "items.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    counts = collections.Counter(f"{it['column']} / {it['split']}" for it in items)
    (args.out_dir / "manifest.json").write_text(json.dumps({
        "seed": SEED, "pool": len(rows), "n_items": len(items), "counts": dict(sorted(counts.items())),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}, indent=2) + "\n")
    print(len(rows), "unused prompts;", dict(counts))


if __name__ == "__main__":
    main()
