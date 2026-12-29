#!/usr/bin/env python3
"""Wording ablation (docs/experiments/wording_ablation_plan.md): is it the number or the sentence that breaks copying?

Every stored v3 `fixed_target` conversation still out of range after turn 2 is continued by one reply under nine
messages that share one sampling seed:

    number   same (the target, again) | other (the best other candidate by the frozen switch_h1 model)
    wording  W0 (the instruction in use) | W1, W2, W3 (same information, other sentences)
             | nocopy (W0 plus "Do not return the previous response unchanged."; same number only)
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

import numpy as np

import common as C
from run import group_of, make_row, vllm_generator  # also puts src/ on the path
from run_v3 import gap, prepare_confirm
from koopman_ae.switched_koopman import first_of_best, hit_probabilities

TURN = 3
TEMPLATES = {
    "W1": "The last version came to {y}. Please revise it to contain exactly {c}. All other requirements in the original "
          "request still apply. Reply with the response alone.",
    "W2": "I counted {y} in what you just wrote. It needs to be exactly {c}, so please change it accordingly. Stick to "
          "everything else I originally asked for, and send only the finished text.",
    "W3": "Exactly {c}: that is what the response must have. The one above has {y}. Edit it to match, leave the other "
          "original requirements satisfied, and give nothing but the response.",
}
NOCOPY, LAST = "Do not return the previous response unchanged. ", "Output only the response."
CONDITIONS = [(n, w) for n in ("same", "other") for w in ("W0", *TEMPLATES)] + [("same", "nocopy")]


def amount(item: dict, n: int) -> str:
    if item["unit"] == "keyword":
        return f'{n} use{"" if n == 1 else "s"} of the word "{item["kwargs"]["keyword"].strip()}"'
    return f"{n} {item['unit'] if n == 1 else C.PLURAL[item['unit']]}"


def message(item: dict, y: int, c: int, wording: str) -> str:
    if wording in TEMPLATES:
        had = amount(item, y) + ("," if wording == "W2" and item["unit"] == "character" else "")  # closes ", counting spaces"
        return TEMPLATES[wording].format(y=had, c=amount(item, c))
    text = C.feedback(item, y, c)
    if wording == "nocopy":
        head, tail = text[:-len(LAST)], text[-len(LAST):]
        if tail != LAST:
            raise ValueError("the instruction in use no longer ends as expected")
        text = head + NOCOPY + tail
    return text


def other_number(item: dict, model, past: list[dict]) -> int:
    """switch_h1's choice at turn 3, without the last request and without the current reading."""
    s, (lo, hi) = C.scale(item), item["allowed"]
    last, y = past[-1]["command"], past[-1]["y"]
    ints = [c for c in C.candidates(item) if c not in (last, y)]
    cand = np.array(ints) / s
    p = hit_probabilities(model, (y / s, past[-2]["y"] / s), last / s, past[-1]["text"] == past[-2]["text"], False, cand,
                          (lo - 0.5) / s, np.inf if hi is None else (hi + 0.5) / s, 1, None)
    return ints[first_of_best(p, cand, C.aim(item) / s)[0]]


def words5(text: str) -> set[tuple]:
    w = text.split()
    return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}


def loose(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def build(items: list[dict], stored: list[dict], models: dict) -> list[dict]:
    turns: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for r in stored:
        turns[r["item_id"]][r["turn"]] = r
    jobs = []
    for it in items:
        t = turns[it["item_id"]]
        if it["column"] == "collie_Para" or 2 not in t or gap(it, t[2]["y"]) == 0:
            continue
        if t[2]["command"] != C.aim(it) or 3 not in t:
            raise ValueError(f"{it['item_id']}: not a stored fixed_target conversation with this target")
        number = {"same": C.aim(it), "other": other_number(it, models[group_of(it)], [t[1], t[2]])}
        chat = [*it["messages"], {"role": "assistant", "content": t[1]["text"]},
                {"role": "user", "content": C.feedback(it, t[1]["y"], t[2]["command"])},
                {"role": "assistant", "content": t[2]["text"]}]
        for n, w in CONDITIONS:
            jobs.append({"item": it, "number": n, "wording": w, "c": number[n], "past": t,
                         "chat": [*chat, {"role": "user", "content": message(it, t[2]["y"], number[n], w)}]})
    return jobs


def to_row(job: dict, seed: int, gen: dict) -> dict:
    it, t, text = job["item"], job["past"], gen["text"]
    r, old = make_row(it, "wording", seed, TURN, job["c"], gen), words5(t[2]["text"])
    return {**r, "number": job["number"], "wording": job["wording"], "y_prev": t[2]["y"], "in_range": gap(it, r["y"]) == 0,
            "copied": text == t[2]["text"], "copied_loose": loose(text) == loose(t[2]["text"]),
            "kept": len(old & words5(text)) / len(old) if old else None,
            "previous_was_copy": t[2]["text"] == t[1]["text"], "stored_copied": t[3]["text"] == t[2]["text"],
            "stored_in_range": gap(it, t[3]["y"]) == 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--tag", required=True, help="tag of the v2.1 excite runs; v3 runs are read from v3_<tag>")
    ap.add_argument("--seed", type=int, required=True, choices=range(3))
    ap.add_argument("--decoding", choices=sorted(C.DECODING), default="sample")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--dry-run", action="store_true", help="build every message, print one conversation; no LLM, no files")
    a = ap.parse_args()
    out = C.run_dir(C.OUT_ROOT, "v3_" + a.tag, "wording", a.seed)
    if out.exists():
        raise FileExistsError(f"{out} exists; outputs are never overwritten")
    source = C.run_dir(C.OUT_ROOT, "v3_" + a.tag, "fixed_target", a.seed)
    agent = json.loads((source / "run_config.json").read_text())["agent_model"]
    if agent != a.agent_model:
        raise ValueError(f"{source.name} was produced by {agent}, not {a.agent_model}")
    path = C.REPO / "datasets/ctrl_bench/v1/items.jsonl"
    items, models, _ = prepare_confirm([it for it in C.load_items(path, None, None) if it["split"] == "eval"], a.seed, a.tag)
    jobs = build(items, [json.loads(x) for x in (source / "rows.jsonl").open()], models[0]["switched"])
    print(f"{len(jobs) // len(CONDITIONS)} conversations x {len(CONDITIONS)} messages = {len(jobs)} generations -> {out}")
    if a.dry_run:
        for unit in sorted({j["item"]["unit"] for j in jobs}):
            first = next(j for j in jobs if j["item"]["unit"] == unit)["item"]["item_id"]
            for j in jobs:
                if j["item"]["item_id"] == first:
                    print(f"  [{unit}] {j['number']:5s} {j['wording']:6s} {j['chat'][-1]['content']}")
        return
    seeds = [C.request_seed(a.seed, j["item"]["item_id"], TURN, "wording") for j in jobs]
    gens = vllm_generator(a)([j["chat"] for j in jobs], seeds)
    C.write_run(out, [to_row(j, a.seed, g) for j, g in zip(jobs, gens)],
                {"agent_model": a.agent_model, "seed": a.seed, "decoding": C.DECODING[a.decoding], "turn": TURN,
                 "max_new_tokens": C.MAX_NEW_TOKENS, "enable_thinking": False, "source": source.name, "excite_tag": a.tag,
                 "templates": TEMPLATES, "nocopy": NOCOPY, "provenance": {**C.provenance(), "protocol": "wording-ablation"}})


if __name__ == "__main__":
    main()
