#!/usr/bin/env python3
"""A3 of koopman_theory_activation_plan.md: push the state before the reply along the copy direction, then generate.

    --stage select   fit prompts, one run per model: choose position and strength, freeze them in selection.json
    --stage eval     eval prompts, one run per seed: none, copy +/-, random +/- (same length) x repeat, lower, higher

Every prompt is a stored conversation at turn 3 whose reading missed the previous request. The last instruction is
rewritten to repeat that request, or to ask for 30% less / 30% more than the current reading. All conditions of a
prompt share their random numbers. The direction is the mean state of copied minus rewritten fit replies, taken within
subtask x turn x request status, at the layer A1 chose; one unit of strength is its length.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import time

import numpy as np

import common as C
from checkers import measure
from extract_activations import transitions

REQUESTS = ("repeat", "lower", "higher")
CONDITIONS = {"none": (None, 0), "copy+": ("copy", 1), "copy-": ("copy", -1), "random+": ("random", 1), "random-": ("random", -1)}
STRENGTHS, POSITIONS = (1.0, 2.0, 4.0, 8.0), ("last", "all")
MAX_PREV_TOKENS, TOKEN_BUDGET, SHIFT = 1024, 120_000, 0.3
MIN_EFFECT, MAX_DAMAGE = 0.10, 0.05


def requests_for(y: int, c_prev: int, unit: str) -> dict[str, int] | None:
    """The three commands, or None when they are not three different requests that all miss the reading."""
    lo, hi = min(y - 1, round((1 - SHIFT) * y)), max(y + 1, round((1 + SHIFT) * y))
    if lo < (0 if unit == "keyword" else 1) or c_prev in (y, lo, hi):
        return None
    return {"repeat": c_prev, "lower": lo, "higher": hi}


def prompts(tag: str, arm: str, seed: int, items: dict[str, dict], n: int) -> list[dict]:
    """n stored turn-3 conversations, one per prompt; seeds take different prompts as far as they last."""
    rows = [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, tag, arm, seed) / "rows.jsonl").open()]
    keys = np.random.default_rng(0).permutation(sorted({it["prompt_key"] for it in items.values()}))
    rank = {k: ((i % 3 - seed) % 3, i) for i, k in enumerate(keys)}
    out, seen = [], set()
    for t in sorted(transitions(rows, items), key=lambda t: (rank[t["meta"]["prompt_key"]], t["meta"]["item_id"])):
        m = t["meta"]
        if m["turn"] != 3 or m["n_tokens_prev"] > MAX_PREV_TOKENS or m["prompt_key"] in seen:
            continue
        asked = requests_for(m["y"], m["c_prev"], items[m["item_id"]]["unit"])
        if asked:
            seen.add(m["prompt_key"])
            out.append({"item": items[m["item_id"]], "chat": t["chat"][:-1], "asked": asked, "y": m["y"],
                        "scale": m["scale"], "previous": t["chat"][-2]["content"]})
    if len(out) < n:
        raise ValueError(f"{len(out)} usable prompts, {n} wanted")
    return out[:n]


def copy_direction(H: np.ndarray, meta: list[dict]) -> np.ndarray:
    cells: dict = collections.defaultdict(lambda: ([], []))
    for i, m in enumerate(meta):
        cells[m["group"], m["turn"], m["c"] == m["c_prev"]][m["copied"]].append(i)
    total, d = 0.0, np.zeros(H.shape[1])
    for rewritten, copied in cells.values():
        if rewritten and copied:
            w = len(rewritten) * len(copied) / (len(rewritten) + len(copied))
            d += w * (H[copied].mean(0, dtype=np.float64) - H[rewritten].mean(0, dtype=np.float64))
            total += w
    return d / total


def random_direction(like: np.ndarray, seed: int, item_id: str) -> np.ndarray:
    """Same length as `like`; a fresh one per prompt, so the control is not one lucky direction."""
    v = np.random.default_rng(C.request_seed(seed, item_id, "random direction")).normal(size=like.shape)
    return v * np.linalg.norm(like) / np.linalg.norm(v)


def pick_tokens(logits, u):
    """vLLM's order: temperature, then top-k and top-p on the full distribution; inverse CDF at u."""
    import torch
    d = C.DECODING["sample"]
    p, idx = torch.softmax(logits.float() / d["temperature"], -1).topk(min(d["top_k"], logits.shape[-1]), -1)
    p = p * ((p.cumsum(-1) - p) < d["top_p"])
    cdf = p.cumsum(-1)
    j = (cdf < u[:, None] * cdf[:, -1:]).sum(-1).clamp(max=p.shape[-1] - 1)
    return idx.gather(1, j[:, None])[:, 0]


def generate(model, ids: list[list[int]], add: np.ndarray, every: list[bool], uniforms: np.ndarray, layer: int,
             eos: set[int], pad: int) -> list[list[int]]:
    """Sample one batch. add[i] joins the output of `layer` at the last prompt token, and at each later token if every[i]."""
    import torch
    dev, B, L = model.device, len(ids), max(map(len, ids))
    x = torch.full((B, L), pad, device=dev)
    mask = torch.zeros((B, L), dtype=torch.long, device=dev)
    for i, row in enumerate(ids):
        x[i, L - len(row):] = torch.tensor(row, device=dev)
        mask[i, L - len(row):] = 1
    push = torch.tensor(np.asarray(add), device=dev, dtype=model.dtype)
    later = push * torch.tensor(every, device=dev, dtype=model.dtype)[:, None]
    U = torch.tensor(uniforms, device=dev, dtype=torch.float32)
    now = {"v": push}

    def hook(_m, _i, o):
        h = (o[0] if isinstance(o, tuple) else o).clone()
        h[:, -1] += now["v"]
        return (h, *o[1:]) if isinstance(o, tuple) else h
    handle = model.model.layers[layer].register_forward_hook(hook)
    out: list[list[int]] = [[] for _ in ids]
    alive, stops = torch.arange(B, device=dev), torch.tensor(sorted(eos), device=dev)
    try:
        with torch.inference_mode():
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            r = model(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
            pos = pos[:, -1:]
            for step in range(U.shape[1]):
                tok = pick_tokens(r.logits[:, -1], U[alive, step])
                for i, t in zip(alive.tolist(), tok.tolist()):
                    out[i].append(t)
                go = ~torch.isin(tok, stops)
                if step + 1 == U.shape[1] or not go.any():
                    break
                cache = r.past_key_values
                if not go.all():
                    keep = go.nonzero()[:, 0]
                    cache.batch_select_indices(keep)
                    alive, tok, mask, pos, later = alive[keep], tok[keep], mask[keep], pos[keep], later[keep]
                now["v"] = later
                mask, pos = torch.cat([mask, mask.new_ones(len(tok), 1)], 1), pos + 1
                r = model(input_ids=tok[:, None], attention_mask=mask, position_ids=pos, past_key_values=cache,
                          use_cache=True, logits_to_keep=1)
    finally:
        handle.remove()
    return out


def repetitive(text: str) -> bool:
    """Fewer than half of the word 5-grams are distinct: the usual look of a broken reply."""
    w = text.split()
    g = [tuple(w[i:i + 5]) for i in range(len(w) - 4)]
    return len(g) >= 20 and len(set(g)) < len(g) / 2


def jobs_for(P: list[dict], seed: int, d: np.ndarray, settings: list[tuple]) -> list[dict]:
    """settings: (condition, position, strength)."""
    jobs = []
    for q in P:
        i = q["item"]["item_id"]
        axis = {"copy": d, "random": random_direction(d, seed, i), None: np.zeros_like(d)}
        for request, c in q["asked"].items():
            chat = [*q["chat"], {"role": "user", "content": C.feedback(q["item"], q["y"], c)}]
            for name, position, strength in settings:
                which, sign = CONDITIONS[name]
                jobs.append({"q": q, "request": request, "c": c, "chat": chat, "condition": name, "position": position,
                             "strength": strength, "add": axis[which] * (sign * strength), "seed": seed})
    return jobs


def run(jobs: list[dict], model, tok, layer: int, eos: set[int]) -> list[dict]:
    texts: dict[str, list[int]] = {}
    for j in jobs:
        s = tok.apply_chat_template(j["chat"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if s not in texts:
            texts[s] = tok(s, add_special_tokens=False)["input_ids"]
        j["ids"] = texts[s]
    order = sorted(range(len(jobs)), key=lambda i: (len(jobs[i]["ids"]), i))
    rows, t0, at = [None] * len(jobs), time.time(), 0
    while at < len(order):
        batch, longest = [], 0
        while at < len(order):
            longest = max(longest, len(jobs[order[at]]["ids"]))
            if batch and (len(batch) + 1) * (longest + C.MAX_NEW_TOKENS) > TOKEN_BUDGET:
                break
            batch.append(order[at])
            at += 1
        J = [jobs[i] for i in batch]
        U = np.stack([np.random.default_rng(C.request_seed(j["seed"], j["q"]["item"]["item_id"], j["request"], "steer"))
                      .random(C.MAX_NEW_TOKENS) for j in J])
        gens = generate(model, [j["ids"] for j in J], np.stack([j["add"] for j in J]),
                        [j["position"] == "all" for j in J], U, layer, eos, tok.pad_token_id)
        for i, j, g in zip(batch, J, gens):
            text, it = tok.decode(g, skip_special_tokens=True).strip(), j["q"]["item"]
            rows[i] = {"item_id": it["item_id"], "prompt_key": it["prompt_key"], "group": f"{it['column']}/{it['unit']}",
                       "seed": j["seed"], "request": j["request"], "condition": j["condition"], "position": j["position"],
                       "strength": j["strength"], "y": j["q"]["y"], "c": j["c"], "scale": j["q"]["scale"],
                       "y_next": measure(it, text), "copied": text == j["q"]["previous"], "repetitive": repetitive(text),
                       "n_tokens": len(g), "cap_hit": g[-1] not in eos, "text": text}
        print(f"{at}/{len(order)} in {time.time() - t0:.0f}s (batch {len(batch)})", flush=True)
    return rows


def damage(rows: list[dict]) -> float:
    return float(np.mean([r["cap_hit"] or r["repetitive"] or not r["text"] for r in rows]))


def choose(rows: list[dict], position: str) -> tuple[dict, list[dict]]:
    """Largest copy-rate gap (+ minus -) among strengths that break at most 5 points more replies than no push."""
    none, table = damage([r for r in rows if r["condition"] == "none"]), []
    for s in STRENGTHS:
        z = {n: [r for r in rows if (r["condition"], r["position"], r["strength"]) == (n, position, s)] for n in ("copy+", "copy-")}
        rate = {n: float(np.mean([r["copied"] for r in v])) for n, v in z.items()}
        hurt = max(map(damage, z.values()))
        table.append({"position": position, "strength": s, "effect": rate["copy+"] - rate["copy-"], "copied": rate,
                      "damage": hurt, "damage_none": none, "allowed": hurt <= none + MAX_DAMAGE})
    ok = [t for t in table if t["allowed"]]
    return (max(ok, key=lambda t: (t["effect"], -t["strength"])) if ok else None), table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("select", "eval"), required=True)
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-prompts", type=int, required=True)
    ap.add_argument("--states-root", type=pathlib.Path, default=pathlib.Path("/scratch/hcao2/ctrl_bench_activations"))
    ap.add_argument("--dry-run", action="store_true", help="prompts, direction and tokens; no model, no files")
    args = ap.parse_args()
    select = args.stage == "select"
    if select and args.seed:
        ap.error("one selection per model: seed 0")
    arm = "steer_select" if select else "steer"
    out = C.run_dir(C.OUT_ROOT, args.tag, arm, args.seed)
    if out.exists():
        raise FileExistsError(f"{out} exists; never overwritten")
    items = {it["item_id"]: it for it in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None)}
    P = prompts(args.tag, "excite" if select else "random", args.seed, items, args.n_prompts)
    assert all(q["item"]["split"] == ("fit" if select else "eval") for q in P)
    chosen = C.run_dir(C.OUT_ROOT, args.tag, "steer_select", 0)
    layer = json.loads((C.REPO / f"results/koopman_theory/a1_{args.tag}.json").read_text())["copy"]["states"]["layer"]
    if select:
        meta, H = [], []
        for s in range(3):
            path = args.states_root / f"activations_{args.tag}_s{s}"
            m = [json.loads(x) for x in (path / "meta.jsonl").open()]
            fit = [i for i, r in enumerate(m) if r["arm"] == "excite"]
            meta += [m[i] for i in fit]
            H.append(np.load(path / "states.npy", mmap_mode="r")[layer][fit])
        d = copy_direction(np.concatenate(H), meta)
        stages = [[*([("none", p, 0.0)] if p == "last" else []),
                   *((n, p, s) for s in STRENGTHS for n in ("copy+", "copy-"))] for p in POSITIONS]
    elif args.dry_run and not chosen.exists():
        d, stages = np.ones(8), [[(n, "last", 1.0) for n in CONDITIONS]]
    else:
        d, pick = np.load(chosen / "direction.npy"), json.loads((chosen / "selection.json").read_text())
        assert pick["layer"] == layer
        stages = [[(n, pick["position"], pick["strength"]) for n in CONDITIONS]]
    plan = [jobs_for(P, args.seed, d, s) for s in stages]
    print(f"{args.stage} {args.tag} seed {args.seed}: {len(P)} prompts, layer {layer}, |d| {np.linalg.norm(d):.3f}, generations "
          f"{[len(j) for j in plan]}{' (the second only if the first moves nothing)' if select else ''}, "
          f"groups {dict(collections.Counter(q['item']['column'] + '/' + q['item']['unit'] for q in P))}", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.agent_model)
    if args.dry_run:
        j = plan[0][0]
        s = tok.apply_chat_template(j["chat"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        print("[dry-run]", repr(s[-420:]))
        return
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(args.agent_model, dtype=torch.bfloat16).to("cuda").eval()
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e])
    t0, rows, pick, tables = time.time(), [], None, []
    for position, jobs in zip(POSITIONS, plan):
        rows += run(jobs, model, tok, layer, eos)
        if select:
            best, table = choose(rows, position)
            tables += table
            print(json.dumps(table, indent=1), flush=True)
            if best and (pick is None or best["effect"] > pick["effect"]):
                pick = best
            if pick and pick["effect"] >= MIN_EFFECT:
                break
    if select and pick is None:  # still recorded below: the rows show why
        print("every strength broke the replies; nothing to freeze")
    C.write_run(out, rows, {"stage": args.stage, "agent_model": args.agent_model, "tag": args.tag, "seed": args.seed,
                            "layer": layer, "n_prompts": len(P), "strengths": STRENGTHS, "shift": SHIFT,
                            "max_previous_tokens": MAX_PREV_TOKENS, "decoding": C.DECODING["sample"],
                            "max_new_tokens": C.MAX_NEW_TOKENS, "seconds": time.time() - t0, "provenance": C.provenance()})
    if select:
        np.save(out / "direction.npy", d)
        (out / "selection_table.json").write_text(json.dumps(tables, indent=1) + "\n")
        if pick is None:
            raise SystemExit(1)
        (out / "selection.json").write_text(json.dumps({**pick, "layer": layer}, indent=1) + "\n")
        print("frozen:", pick)


if __name__ == "__main__":
    main()
