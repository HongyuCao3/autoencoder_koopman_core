#!/usr/bin/env python3
"""RE-Control step-size trial (docs/experiments/ctrl_bench_protocol_v2.md section 5).

Reloads the value network of a finished re_control run and samples its VALIDATION
prompts (fit split, unseen by the value network) at step sizes 0 (unsteered), 3, 10
and 30. Eval prompts are never touched. The verdict rule was written before the run.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

import common as C
from checkers import measure, passed, reward
from re_control import ASCENT_STEPS, VALIDATION_SHARE, ValueFunction, ascend, generate, in_batches

STEP_SIZES = (0.0, 3.0, 10.0, 30.0)
NEW = (10.0, 30.0)
SAMPLES = 4


def validation_items(seed: int) -> list[dict]:
    """The same split re_control.py makes."""
    fit = [it for it in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None) if it["split"] == "fit"]
    order = np.random.default_rng([seed, 1]).permutation(len(fit))
    return [fit[i] for i in order[:max(1, round(len(fit) * VALIDATION_SHARE))]]


def summarize(rows: list[dict]) -> dict:
    """Mean reward per step size, and each step minus unsteered, bootstrapped over prompts."""
    ids = sorted({r["item_id"] for r in rows})
    table = {lr: np.array([np.mean([r["reward"] for r in rows if r["item_id"] == i and r["step_size"] == lr])
                           for i in ids]) for lr in STEP_SIZES}
    draw = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
    out = {}
    for lr in STEP_SIZES:
        diff = table[lr] - table[0.0]
        mine = [r for r in rows if r["step_size"] == lr]
        out[str(lr)] = {"reward": float(table[lr].mean()), "minus_unsteered": float(diff.mean()),
                        "ci95": np.percentile(diff[draw].mean(1), [2.5, 97.5]).tolist(),
                        "pass": float(np.mean([r["passed"] for r in mine])),
                        "cap_hit": float(np.mean([r["cap_hit"] for r in mine])),
                        "tokens": float(np.mean([r["n_tokens"] for r in mine]))}
    out["new_grid_wins"] = any(out[str(lr)]["ci95"][0] > 0 for lr in NEW)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dry-run", action="store_true", help="split, value network and verdict code; no model, no files")
    args = ap.parse_args()
    source = C.run_dir(C.OUT_ROOT, args.tag, "re_control", args.seed)
    out = C.run_dir(C.OUT_ROOT, args.tag, "re_control_step_trial", args.seed)
    if out.exists():
        raise FileExistsError(f"{out} exists; outputs are never overwritten")
    val = validation_items(args.seed)
    trained = json.loads((source / "run_config.json").read_text())
    if trained["agent_model"] != args.agent_model:
        ap.error(f"value network was trained on {trained['agent_model']}")
    weights = torch.load(source / "value.pt", map_location="cpu")
    value = ValueFunction(weights["net.0.weight"].shape[1])
    value.load_state_dict(weights)
    print(f"{len(val)} validation prompts x {SAMPLES} samples x step sizes {STEP_SIZES}: "
          f"{len(val) * SAMPLES * len(STEP_SIZES)} generations")
    if args.dry_run:
        h = torch.randn(2, weights["net.0.weight"].shape[1])
        assert torch.equal(ascend(value, h, 0.0, 2), h)
        fake = [{"item_id": it["item_id"], "step_size": lr, "reward": reward(it, "a b") + (lr == 10.0), "passed": False,
                 "cap_hit": False, "n_tokens": 1} for it in val for lr in STEP_SIZES]
        verdict = summarize(fake)
        assert verdict["new_grid_wins"] and verdict["3.0"]["minus_unsteered"] == 0
        print("[dry-run] ok; no model, no files")
        return
    config = {"agent_model": args.agent_model, "arm": "re_control_step_trial", "seed": args.seed,
              "value_network": str(source / "value.pt"), "step_sizes": STEP_SIZES, "ascent_steps": ASCENT_STEPS,
              "samples_per_prompt": SAMPLES, "decoding": C.DECODING["sample"], "max_new_tokens": C.MAX_NEW_TOKENS,
              "enable_thinking": False, "n_items": {"validation": len(val)}, "provenance": C.provenance()}

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.agent_model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.agent_model, dtype=torch.bfloat16).to("cuda").eval()
    value.to("cuda")

    def prompt_tokens(messages):
        return len(tokenizer(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=False))["input_ids"])

    repeated = [it for it in val for _ in range(SAMPLES)]
    rows = []
    for lr in STEP_SIZES:
        rng = torch.Generator("cuda").manual_seed(C.request_seed(args.seed, "step_trial"))
        steer = (lambda h: ascend(value, h, lr, ASCENT_STEPS)) if lr else None
        gens = in_batches(repeated, args.batch_size, lambda chats: generate(
            model, tokenizer, chats, C.DECODING["sample"], rng, steer=steer), prompt_tokens)
        for k, (it, g) in enumerate(zip(repeated, gens)):
            rows.append({"item_id": it["item_id"], "column": it["column"], "unit": it["unit"], "step_size": lr,
                         "sample": k % SAMPLES, "reference": it["reference"], "y": measure(it, g["text"]),
                         "passed": passed(it, g["text"]), "reward": reward(it, g["text"]), "text": g["text"],
                         "n_tokens": g["tokens"], "cap_hit": g["cap_hit"]})
        print(f"step size {lr}: mean reward {np.mean([r['reward'] for r in rows if r['step_size'] == lr]):.4f}", flush=True)
    C.write_run(out, rows, {**config, "summary": summarize(rows)})
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
