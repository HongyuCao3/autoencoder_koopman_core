#!/usr/bin/env python3
"""ctrl_bench: RE-Control for Qwen3, written from the paper (arXiv 2406.05954).

The authors' repository supports LLaMA / Vicuna / Falcon only and carries no
licence, so nothing is copied from it. The method as implemented here:

  1. sample replies to the FIT prompts and keep the last hidden state (the input
     of the LM head) at every generated token;
  2. train a value MLP V(h): the last token regresses the reply's reward, every
     earlier token regresses V of the next token (gradient stopped);
  3. at decoding time move the current token's hidden state by gradient ascent on
     V, h <- h + lr * dV/dh, for n steps, then apply the LM head and sample.

Step size is chosen on held-out FIT prompts by mean reward. Reward is the checker
score TMPC also gets (checkers.reward). Single reply per prompt: the method
steers one generation and has no feedback turn.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch
from torch import nn

import common as C
from checkers import measure, passed, reward

SAMPLES_PER_PROMPT = 8
VALUE_HIDDEN = 4096
VALUE_LR = 1e-4
VALUE_EPOCHS = 100
ASCENT_STEPS = 30
STEP_SIZES = (0.1, 0.3, 1.0, 3.0)
VALIDATION_SHARE = 0.25
BATCH_TOKENS = 150_000  # prompt + cap, padded; ~22 GB of KV cache on Qwen3-4B / 8B


class ValueFunction(nn.Module):
    def __init__(self, dim: int, hidden: int = VALUE_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


def ascend(value: ValueFunction, h: torch.Tensor, lr: float, steps: int) -> torch.Tensor:
    x = h.detach().float()
    with torch.enable_grad():
        for _ in range(steps):
            x = x.requires_grad_(True)
            grad, = torch.autograd.grad(value(x).sum(), x)
            x = (x + lr * grad).detach()
    return x.to(h.dtype)


def pick(logits: torch.Tensor, decoding: dict, rng: torch.Generator) -> torch.Tensor:
    if decoding["temperature"] == 0:
        return logits.argmax(-1)
    top, idx = (logits.float() / decoding["temperature"]).topk(min(decoding["top_k"], logits.shape[-1]), dim=-1)
    p = top.softmax(-1)
    p = p.masked_fill(p.cumsum(-1) - p >= decoding["top_p"], 0.0)
    return idx.gather(-1, torch.multinomial(p, 1, generator=rng)).squeeze(-1)


@torch.no_grad()
def generate(model, tokenizer, conversations, decoding, rng, max_new_tokens=C.MAX_NEW_TOKENS,
             steer=None, keep_states=False) -> list[dict]:
    """Batched sampling; `steer` maps the last hidden state before the LM head."""
    prompts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for c in conversations]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    stop = torch.tensor(sorted({tokenizer.eos_token_id, *np.atleast_1d(model.generation_config.eos_token_id).tolist()}),
                        device=model.device)
    ids, mask, cache = enc["input_ids"], enc["attention_mask"], None
    position = (mask.cumsum(-1) - 1).clamp(min=0)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=model.device)
    tokens, states = [], []
    for _ in range(max_new_tokens):
        out = model.model(input_ids=ids, attention_mask=mask, position_ids=position, past_key_values=cache,
                          use_cache=True)
        cache, h = out.past_key_values, out.last_hidden_state[:, -1]
        if steer is not None:
            h = steer(h)
        nxt = pick(model.lm_head(h), decoding, rng).masked_fill(done, tokenizer.pad_token_id)
        tokens.append(nxt)
        if keep_states:
            states.append(h.float().cpu().half())
        done = done | torch.isin(nxt, stop)
        if done.all():
            break
        ids, position = nxt[:, None], position[:, -1:] + 1
        mask = torch.cat([mask, mask.new_ones(len(prompts), 1)], dim=1)
    seqs = torch.stack(tokens, 1).cpu()
    ends = torch.isin(seqs, stop.cpu())
    results = []
    for i, seq in enumerate(seqs):
        n = int(ends[i].float().argmax()) + 1 if ends[i].any() else len(seq)
        r = {"text": tokenizer.decode(seq[:n], skip_special_tokens=True).strip(), "tokens": n,
             "cap_hit": not bool(ends[i].any())}
        if keep_states:
            r["states"] = torch.stack([s[i] for s in states[:n]])
        results.append(r)
    return results


def in_batches(items: list[dict], size: int, fn, length) -> list[dict]:
    """Longest prompts first so a batch pads little; results come back in input order.

    A batch holds at most `size` prompts and BATCH_TOKENS padded tokens.
    """
    lengths = [length(it["messages"]) for it in items]
    order = sorted(range(len(items)), key=lambda i: -lengths[i])
    out: list = [None] * len(items)
    while order:
        n = min(size, max(1, BATCH_TOKENS // (lengths[order[0]] + C.MAX_NEW_TOKENS)))
        chunk, order = order[:n], order[n:]
        for i, r in zip(chunk, fn([items[i]["messages"] for i in chunk])):
            out[i] = r
    return out


def value_loss(value: ValueFunction, states: list[torch.Tensor], rewards: torch.Tensor) -> torch.Tensor:
    """Terminal regression plus one-step consistency, averaged over replies."""
    v = value(torch.cat(states)).split([len(s) for s in states])
    terminal = torch.stack([x[-1] for x in v])
    step = [((x[:-1] - x[1:].detach()) ** 2).sum() for x in v]
    return ((terminal - rewards) ** 2).mean() + torch.stack(step).mean()


def train_value(replies: list[dict], rewards: list[float], device, seed: int, epochs: int = VALUE_EPOCHS,
                batch: int = 32, hidden: int = VALUE_HIDDEN) -> tuple[ValueFunction, list[float]]:
    torch.manual_seed(seed)
    value = ValueFunction(replies[0]["states"].shape[-1], hidden).to(device)
    opt = torch.optim.Adam(value.parameters(), lr=VALUE_LR)
    y = torch.tensor(rewards, dtype=torch.float32, device=device)
    history = []
    for _ in range(epochs):
        total = 0.0
        for chunk in torch.randperm(len(replies)).split(batch):
            loss = value_loss(value, [replies[i]["states"].to(device).float() for i in chunk.tolist()], y[chunk])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(chunk)
        history.append(total / len(replies))
    return value, history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--items", type=pathlib.Path, default=C.REPO / "datasets/ctrl_bench/v1/items.jsonl")
    ap.add_argument("--columns", nargs="+", default=None)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--decoding", choices=sorted(C.DECODING), default="sample")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-root", type=pathlib.Path, default=C.OUT_ROOT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = C.run_dir(args.out_root, args.tag, "re_control", args.seed)
    if out.exists():
        raise FileExistsError(f"{out} exists; outputs are never overwritten")
    items = C.load_items(args.items, args.columns, args.max_items)
    fit = [it for it in items if it["split"] == "fit"]
    held_out = [it for it in items if it["split"] == "eval"]
    order = np.random.default_rng([args.seed, 1]).permutation(len(fit))
    n_val = max(1, round(len(fit) * VALIDATION_SHARE))
    val, train = [fit[i] for i in order[:n_val]], [fit[i] for i in order[n_val:]]
    train = [it for it in train for _ in range(SAMPLES_PER_PROMPT)]
    print(f"RE-Control: {len(train)} training replies, {len(val)} x {len(STEP_SIZES)} tuning replies, "
          f"{len(held_out)} eval replies")
    if args.dry_run:
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.agent_model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.agent_model, dtype=torch.bfloat16).to("cuda").eval()
    rng = torch.Generator("cuda").manual_seed(args.seed)
    decoding = C.DECODING[args.decoding]

    def prompt_tokens(messages):
        return len(tokenizer(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=False))["input_ids"])

    def sample(batch_items, steer=None, keep_states=False):
        return in_batches(batch_items, args.batch_size, lambda chats: generate(
            model, tokenizer, chats, decoding, rng, steer=steer, keep_states=keep_states), prompt_tokens)

    replies = sample(train, keep_states=True)
    value, losses = train_value(replies, [reward(it, r["text"]) for it, r in zip(train, replies)], "cuda", args.seed)
    print(f"value loss {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)
    del replies
    tuning = {}
    for lr in STEP_SIZES:
        tried = sample(val, steer=lambda h: ascend(value, h, lr, ASCENT_STEPS))
        tuning[lr] = float(np.mean([reward(it, r["text"]) for it, r in zip(val, tried)]))
        print(f"step size {lr}: mean validation reward {tuning[lr]:.4f}", flush=True)
    best = max(tuning, key=tuning.get)
    rows = []
    for it, g in zip(held_out, sample(held_out, steer=lambda h: ascend(value, h, best, ASCENT_STEPS))):
        rows.append({"item_id": it["item_id"], "prompt_key": it["prompt_key"], "column": it["column"],
                     "unit": it["unit"], "arm": "re_control", "seed": args.seed, "turn": 1, "command": None,
                     "reference": it["reference"], "y": measure(it, g["text"]), "passed": passed(it, g["text"]),
                     "text": g["text"], "n_tokens": g["tokens"], "cap_hit": g["cap_hit"]})
    C.write_run(out, rows, {
        "agent_model": args.agent_model, "arm": "re_control", "seed": args.seed, "decoding": decoding,
        "max_new_tokens": C.MAX_NEW_TOKENS, "enable_thinking": False, "items": str(args.items),
        "columns": args.columns, "max_items": args.max_items, "n_items": {"fit": len(fit), "eval": len(held_out)},
        "samples_per_prompt": SAMPLES_PER_PROMPT, "value_hidden": VALUE_HIDDEN, "value_lr": VALUE_LR,
        "value_epochs": VALUE_EPOCHS, "ascent_steps": ASCENT_STEPS, "validation_reward_by_step_size": tuning,
        "step_size": best, "value_loss_first_last": [losses[0], losses[-1]], "provenance": C.provenance()})
    torch.save(value.state_dict(), out / "value.pt")


if __name__ == "__main__":
    main()
