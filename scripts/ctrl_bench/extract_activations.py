#!/usr/bin/env python3
"""A1 of koopman_theory_activation_plan.md: the hidden state just before a reply starts.

Rebuilds the conversation of every stored correction turn (`excite`: fit prompts, `random`: eval prompts), runs one
forward pass on it, and keeps the residual stream at the last prompt token after every layer. Generates nothing.
`collie_Para` is left out, as in the copying diagnosis: its count is met at once, so its copies are not stalls.

Check that the rebuilt prompt is the one the reply was sampled from: decoding used top-k 20, so the reply's first
token must rank in the model's top 20. The run fails below 95%.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import time

import numpy as np

import common as C

ARMS = {"excite": "fit", "random": "eval"}
SKIP = ("collie_Para",)
TOP_K, MIN_IN_TOP = C.DECODING["sample"]["top_k"], 0.95


def transitions(rows: list[dict], items: dict[str, dict]) -> list[dict]:
    """One record per correction turn: the chat that produced the reply, and what a black-box controller sees."""
    by: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for r in rows:
        if r["column"] not in SKIP:
            by[r["item_id"]][r["turn"]] = r
    out = []
    for i, t in by.items():
        it, chat = items[i], [*items[i]["messages"], {"role": "assistant", "content": t[1]["text"]}]
        for k in range(2, max(t) + 1):
            p, q, before = t[k - 1], t[k], t.get(k - 2)
            chat = [*chat, {"role": "user", "content": C.feedback(it, p["y"], q["command"])}]
            out.append({"chat": chat, "reply": q["text"], "meta": {
                "item_id": i, "prompt_key": q["prompt_key"], "group": f"{q['column']}/{q['unit']}", "arm": q["arm"],
                "seed": q["seed"], "turn": k, "scale": C.scale(it), "y": p["y"], "y_prev": (before or p)["y"],
                "c": q["command"], "c_prev": p["command"], "mode": bool(before) and before["text"] == p["text"],
                "n_tokens_prev": p["n_tokens"], "copied": q["text"] == p["text"], "y_next": q["y"]}})
            chat = [*chat, {"role": "assistant", "content": q["text"]}]
    return out


def last_token_states(model, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Residual stream after each layer, and the logits, both at the last token. Shapes (layers, d), (vocab,)."""
    import torch
    kept: list = []
    hooks = [layer.register_forward_hook(
        lambda _m, _i, o: kept.append((o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu()))
        for layer in model.model.layers]
    try:
        with torch.inference_mode():
            out = model(input_ids=torch.tensor([ids], device=model.device), use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(kept).numpy(), out.logits[0, -1].float().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-root", type=pathlib.Path, required=True)
    ap.add_argument("--max-per-arm", type=int, default=None, help="timing trial only")
    ap.add_argument("--dry-run", action="store_true", help="rebuild and tokenize; no model, no files")
    args = ap.parse_args()
    out = args.out_root / f"activations_{args.tag}_s{args.seed}"
    if out.exists():
        raise FileExistsError(f"{out} exists; never overwritten")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.agent_model)
    items = {it["item_id"]: it for it in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None)}
    todo = []
    for arm, split in ARMS.items():
        rows = [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, args.tag, arm, args.seed) / "rows.jsonl").open()]
        assert all(items[r["item_id"]]["split"] == split for r in rows), f"{arm} holds prompts outside {split}"
        todo += transitions(rows, items)[:args.max_per_arm]
    for t in todo:
        text = tok.apply_chat_template(t["chat"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        t["ids"] = tok(text, add_special_tokens=False)["input_ids"]
        t["first"] = (tok(t["reply"], add_special_tokens=False)["input_ids"] or [tok.eos_token_id])[0]
    n = [len(t["ids"]) for t in todo]
    print(f"{len(todo)} forward passes, tokens median {np.median(n):.0f} max {max(n)} total {sum(n)}, "
          f"copied {np.mean([t['meta']['copied'] for t in todo]):.3f}", flush=True)
    assert max(n) <= C.MAX_MODEL_LEN
    if args.dry_run:
        print("[dry-run] tail of the first prompt:", repr(tok.decode(todo[0]["ids"][-60:])))
        return
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(args.agent_model, dtype=torch.bfloat16).to("cuda").eval()
    H = np.empty((model.config.num_hidden_layers, len(todo), model.config.hidden_size), np.float32)
    t0 = time.time()
    for j, t in enumerate(todo):
        H[:, j], logits = last_token_states(model, t["ids"])
        t["meta"]["first_token_rank"] = int((logits > logits[t["first"]]).sum())
        if j in (99, 999) or (j + 1) % 2000 == 0:
            print(f"{j + 1}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    inside = float(np.mean([t["meta"]["first_token_rank"] < TOP_K for t in todo]))
    print(f"first token in the top {TOP_K}: {inside:.4f}")
    assert np.isfinite(H).all()
    if inside < MIN_IN_TOP:
        raise RuntimeError("the rebuilt prompts are not the ones the replies were sampled from; nothing written")
    out.mkdir(parents=True)
    np.save(out / "states.npy", H)
    (out / "meta.jsonl").write_text("".join(json.dumps(t["meta"]) + "\n" for t in todo))
    (out / "run_config.json").write_text(json.dumps({
        "agent_model": args.agent_model, "tag": args.tag, "seed": args.seed, "arms": ARMS, "skipped_columns": SKIP,
        "position": "last prompt token", "layout": "layer, row, dim", "max_per_arm": args.max_per_arm,
        "first_token_in_top_k": inside, "seconds": time.time() - t0, "provenance": C.provenance()}, indent=2) + "\n")
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
