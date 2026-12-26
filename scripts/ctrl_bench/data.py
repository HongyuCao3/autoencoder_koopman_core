#!/usr/bin/env python3
"""Build datasets/ctrl_bench/v1/items.jsonl from the public benchmark files.

Protocol: docs/experiments/ctrl_bench_protocol_v1.md section 2. COLLIE ships a
pickle, so it is read through an unpickler that admits COLLIE's own constraint
classes and nothing else. Zero GPU; refuses to overwrite.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import pickle

import collie.constraints as collie_constraints
import numpy as np
import pandas as pd
from checkers import COLLIE, passed

REPO = pathlib.Path(__file__).resolve().parents[2]
SPLIT_SEED = 20261226
FIT_SHARE = 1 / 3
COLLIE_CAP = 150
IF_COLUMNS = {
    "count:word_count_range": ("WC", "word"), "count:unique_word_count": ("UWC", "unique word"),
    "length_constraints:number_words": ("WC", "word"), "length_constraints:number_sentences": ("NS", "sentence"),
    "length_constraints:number_paragraphs": ("NP", "paragraph"), "keywords:frequency": ("KF", "keyword"),
}
COLLIE_COLUMNS = {"c01": ("Word", "character"), "c02": ("Word", "character"), "c03": ("Word", "character"),
                  "c04": ("Sent", "character"), "c05": ("Sent", "word"), "c06a": ("Sent", "word"),
                  "c09": ("Para", "sentence"), "c10": ("Para", "sentence"), "c11": ("Para", "sentence"),
                  "c12": ("Para", "sentence")}
COLLIE_AT_LEAST = {"c01", "c06a", "c11"}


class CollieUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "collie.constraints" and isinstance(getattr(collie_constraints, name, None), type):
            return getattr(collie_constraints, name)
        if (module, name) == ("dill._dill", "_eval_repr"):
            return lambda s: {"Ellipsis": Ellipsis}[s]
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def clean(kwargs) -> dict:
    out = {}
    for k, v in dict(kwargs).items():
        if v is None or (isinstance(v, float) and v != v):
            continue
        out[k] = int(v) if isinstance(v, float) else v
    return out


def allowed_range(constraint_id: str, k: dict) -> tuple[int, int | None]:
    """Counts the official checker accepts, as [lo, hi]; hi None means unbounded."""
    if constraint_id == "count:word_count_range":
        return k["min_words"], k["max_words"]
    if constraint_id == "count:unique_word_count":
        return k["N"], None
    if constraint_id == "length_constraints:number_paragraphs":
        return k["num_paragraphs"], k["num_paragraphs"]
    n = k[{"length_constraints:number_words": "num_words", "length_constraints:number_sentences": "num_sentences",
           "keywords:frequency": "frequency"}[constraint_id]]
    return (n, None) if k["relation"] == "at least" else (0, n - 1)


def reference_of(lo: int, hi: int | None) -> int:
    """Exact value; range -> midpoint; at least N -> N; less than N -> N - 1."""
    return lo if hi is None else hi if lo == 0 else round((lo + hi) / 2)


def item(benchmark, column, unit, constraint_id, kwargs, messages, allowed, source) -> dict:
    key = hashlib.sha256(messages[0]["content"].encode()).hexdigest()[:12]
    return {"item_id": f"{benchmark}-{column}-{source}", "prompt_key": key, "benchmark": benchmark,
            "column": f"{benchmark}_{column}", "unit": unit, "constraint_id": constraint_id, "kwargs": kwargs,
            "messages": messages, "allowed": list(allowed), "reference": reference_of(*allowed)}


def ifbench_items(paths: list[pathlib.Path]) -> list[dict]:
    out = []
    for path in paths:
        for i, r in enumerate(pd.read_parquet(path).itertuples()):
            cid = r.instruction_id_list[0]
            if cid not in IF_COLUMNS or cid in ("keywords:frequency", "length_constraints:number_words"):
                continue
            column, unit = IF_COLUMNS[cid]
            k = clean(r.kwargs[0])
            # The released paragraph prompts ask for "* * *", which the official
            # checker (splits on "***") can never accept.
            messages = [{"role": m["role"], "content": m["content"]} for m in r.messages]
            if column == "NP":
                messages[-1]["content"] = messages[-1]["content"].replace("* * *", "***")
            out.append(item("ifbench", column, unit, cid, k, messages, allowed_range(cid, k), f"{path.stem}-{i}"))
    return out


def ifeval_items(path: pathlib.Path) -> list[dict]:
    out = []
    for line in path.open():
        r = json.loads(line)
        for j, (cid, k) in enumerate(zip(r["instruction_id_list"], r["kwargs"])):
            if cid in IF_COLUMNS:
                column, unit = IF_COLUMNS[cid]
                k = clean(k)
                out.append(item("ifeval", column, unit, cid, k, [{"role": "user", "content": r["prompt"]}],
                                allowed_range(cid, k), f"{r['key']}-{j}"))
    return out


def collie_items(path: pathlib.Path, rng: np.random.Generator) -> list[dict]:
    pools: dict[str, dict[str, list[dict]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    seen: set[str] = set()
    for name, rows in CollieUnpickler(path.open("rb")).load().items():
        cid = name.split("_")[1]
        if cid not in COLLIE_COLUMNS:
            continue
        column, unit = COLLIE_COLUMNS[cid]
        for i, r in enumerate(rows):
            targets = r["targets"]
            if str(COLLIE[cid]()) != str(r["constraint"]):
                raise ValueError(f"{name}[{i}]: rebuilt constraint differs from the released one")
            n = targets[0] if isinstance(targets, list) else targets
            it = item("collie", column, unit, cid, {"targets": targets}, [{"role": "user", "content": r["prompt"]}],
                      (n, None if cid in COLLIE_AT_LEAST else n), f"{name}-{i}")
            if passed(it, r["example"]) != bool(r["constraint"].check(r["example"], targets)):
                raise ValueError(f"{name}[{i}]: rebuilt constraint disagrees with the released one")
            # Drop items whose own reference text fails, and verbatim repeats of a prompt.
            if passed(it, r["example"]) and it["prompt_key"] not in seen:
                seen.add(it["prompt_key"])
                pools[column][cid].append(it)
    out = []
    for by_type in pools.values():
        # Equal share per constraint structure, smallest pools first.
        left, types = COLLIE_CAP, sorted(by_type, key=lambda c: len(by_type[c]))
        for i, cid in enumerate(types):
            take = min(len(by_type[cid]), left // (len(types) - i))
            out += [by_type[cid][j] for j in sorted(rng.permutation(len(by_type[cid]))[:take])]
            left -= take
    return out


def assign_split(items: list[dict], rng: np.random.Generator) -> None:
    """Fit/eval by prompt: a prompt shared by several items or columns lands on one side."""
    split: dict[str, str] = {}
    for group in sorted({(it["column"], it["unit"]) for it in items}):
        keys = sorted({it["prompt_key"] for it in items if (it["column"], it["unit"]) == group})
        want = round(len(keys) * FIT_SHARE) - sum(split.get(k) == "fit" for k in keys)
        fresh = [k for k in keys if k not in split]
        order = rng.permutation(len(fresh))
        for rank, j in enumerate(order):
            split[fresh[j]] = "fit" if rank < want else "eval"
    for it in items:
        it["split"] = split[it["prompt_key"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ifbench", type=pathlib.Path, nargs="+", required=True, help="multi-turn parquet files")
    ap.add_argument("--ifeval", type=pathlib.Path, required=True)
    ap.add_argument("--collie", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, default=REPO / "datasets/ctrl_bench/v1")
    args = ap.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f"{args.out_dir} exists; refusing to overwrite")
    rng = np.random.default_rng(SPLIT_SEED)
    items = ifbench_items(args.ifbench) + ifeval_items(args.ifeval) + collie_items(args.collie, rng)
    assign_split(items, rng)
    if len({it["item_id"] for it in items}) != len(items):
        raise ValueError("duplicate item ids")
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "items.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    counts = collections.Counter((it["column"], it["unit"], it["split"]) for it in items)
    sources = [*args.ifbench, args.ifeval, args.collie]
    (args.out_dir / "manifest.json").write_text(json.dumps({
        "split_seed": SPLIT_SEED, "collie_cap": COLLIE_CAP, "n_items": len(items),
        "counts": {" / ".join(k): v for k, v in sorted(counts.items())},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}, indent=2) + "\n")
    for k, v in sorted(counts.items()):
        print(*k, v)


if __name__ == "__main__":
    main()
