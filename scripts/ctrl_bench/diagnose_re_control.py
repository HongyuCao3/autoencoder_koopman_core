#!/usr/bin/env python3
"""Why does RE-Control match base? Teacher-forced check of a trained value function.

Reads the unsteered `base` replies on eval prompts (never used to train V) and asks:
  1. does V rank replies by reward, at the first and at the last token?
  2. how far does each step size move the next-token distribution, against a random
     direction of the same length?
Writes one JSON per shard outside outputs/. No sampling, no GPU needed.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

import common as C
from checkers import reward
from re_control import ASCENT_STEPS, ValueFunction, ascend

STEP_SIZES = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--per-column", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=700, help="prompt + reply; longer ones are skipped")
    ap.add_argument("--positions", type=int, default=24, help="reply tokens per item used for the step-size sweep")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.agent_model)
    items = {it["item_id"]: it for it in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None)}
    rows = [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, args.tag, "base", args.seed) / "rows.jsonl").open()]
    by_column: dict[str, list] = {}
    for i in np.random.default_rng(0).permutation(len(rows)):
        r = rows[i]
        kept = by_column.setdefault(r["column"], [])
        if len(kept) >= args.per_column or r["cap_hit"]:
            continue
        head = tok(tok.apply_chat_template(items[r["item_id"]]["messages"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False), add_special_tokens=False)["input_ids"]
        ids = head + tok(r["text"], add_special_tokens=False)["input_ids"]
        if len(ids) <= args.max_tokens and len(ids) > len(head):
            kept.append((r, len(head), ids))
    chosen = [x for c in sorted(by_column) for x in by_column[c]][args.shard::args.shards]

    model = AutoModelForCausalLM.from_pretrained(args.agent_model, dtype=torch.float32).eval()
    weights = torch.load(C.run_dir(C.OUT_ROOT, args.tag, "re_control", args.seed) / "value.pt", map_location="cpu")
    value = ValueFunction(weights["net.0.weight"].shape[1])
    value.load_state_dict(weights)
    value.float()
    temperature = C.DECODING["sample"]["temperature"]
    torch.manual_seed(args.shard)
    result = []
    for r, start, ids in chosen:
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([ids])).last_hidden_state[0, start - 1:]  # last one emits EOS
            v = value(h)
        pos = torch.linspace(0, len(h) - 1, min(args.positions, len(h))).long().unique()
        x = h[pos]
        with torch.no_grad():
            logp = (model.lm_head(x) / temperature).log_softmax(-1)
        sweep = {}
        for lr in STEP_SIZES:
            y = ascend(value, x, lr, ASCENT_STEPS)
            u = y - x
            noise = torch.randn_like(u)
            noise *= u.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True)
            with torch.no_grad():
                new = (model.lm_head(y) / temperature).log_softmax(-1)
                rand = (model.lm_head(x + noise) / temperature).log_softmax(-1)
                sweep[lr] = {
                    "shift_share": float((u.norm(dim=-1) / x.norm(dim=-1)).mean()),
                    "value_gain": float((value(y) - value(x)).mean()),
                    "tv": float(0.5 * (new.exp() - logp.exp()).abs().sum(-1).mean()),
                    "tv_random": float(0.5 * (rand.exp() - logp.exp()).abs().sum(-1).mean()),
                    "argmax_changed": float((new.argmax(-1) != logp.argmax(-1)).float().mean())}
        result.append({"item_id": r["item_id"], "column": r["column"], "reward": reward(items[r["item_id"]], r["text"]),
                       "passed": r["passed"], "n_tokens": len(h), "v_first": float(v[0]), "v_last": float(v[-1]),
                       "v_mean": float(v.mean()), "h_norm": float(x.norm(dim=-1).mean()), "sweep": sweep})
        print(r["item_id"], len(ids), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"shard{args.shard}.json").open("x") as fh:
        json.dump(result, fh)


if __name__ == "__main__":
    main()
