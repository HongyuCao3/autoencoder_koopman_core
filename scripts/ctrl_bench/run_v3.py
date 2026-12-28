#!/usr/bin/env python3
"""ctrl_bench protocol v3. --stage dev: closed loop on the FIT prompts, cross-fitted.
--stage confirm: held-out prompts, models fitted on all fit prompts.

    fixed_target  asks for the target every turn
    dither        target, neighbouring candidate, target, ...; no model
    kompas        the paper's controller: affine model, held command, H = 3
    linear_enum   the same affine model, all command sequences over the remaining turns
    switch_h1     copy-mode Koopman operator, one step ahead
    switch_enum   copy-mode Koopman operator, all command sequences over the remaining turns

Every arm stops at the first reading inside the allowed range and delivers it;
with none, it delivers the reading closest to the range (earliest on ties).
The official checker is never consulted. Models come from the stored excite
runs, never fitted on a prompt they control. Sampling seed s uses
the excite run of seed s % 3.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

import common as C  # noqa: E402
from checkers import measure  # noqa: E402
from koopman_ae.command_mpc import lagged_state, model_from_dict, select_command  # noqa: E402
from koopman_ae.switched_koopman import (affine_sequence_costs, first_of_best, fit_switched,  # noqa: E402
                                         hit_probabilities)
from run import fit_models, group_of, make_row, vllm_generator  # noqa: E402

ARMS = ("fixed_target", "dither", "kompas", "linear_enum", "switch_h1", "switch_enum")
FOLDS = 5
EXCITE_SEEDS = 3


def gap(item: dict, y: int) -> int:
    lo, hi = item["allowed"]
    return max(lo - y, 0 if hi is None else y - hi, 0)


def folds(items: list[dict]) -> dict[str, int]:
    """prompt_key -> fold, dealt round-robin inside each group so every group is in every training set."""
    out: dict[str, int] = {}
    for g in sorted({group_of(it) for it in items}):
        fresh = sorted({it["prompt_key"] for it in items if group_of(it) == g} - set(out))
        out.update({k: i % FOLDS for i, k in enumerate(fresh)})
    return out


def switched_rows(rows: list[dict]) -> list[dict]:
    by: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for r in rows:
        by[r["item_id"]][r["turn"]] = r
    out = []
    for t in by.values():
        s = C.scale(t[1])
        for k in range(1, max(t)):
            p, q, before = t[k], t[k + 1], t.get(k - 1)
            out.append({"group": group_of(p), "y": p["y"] / s, "y_prev": (before or p)["y"] / s, "c": q["command"] / s,
                        "c_prev": p["command"] / s, "mode": bool(before) and before["text"] == p["text"],
                        "first": k == 1, "copied": p["text"] == q["text"], "y_next": q["y"] / s})
    return out


def fold_models(excite: list[dict], fold_of: dict[str, int]) -> dict[int, dict]:
    out = {}
    for f in range(FOLDS):
        train = [r for r in excite if fold_of[r["prompt_key"]] != f]
        out[f] = {"affine": fit_models(train), "switched": fit_switched(switched_rows(train))}
    return out


def dither_command(item: dict, turn: int) -> int:
    """Even turns ask for the target; odd ones for the next candidate, on the slack side of a one-sided limit."""
    if turn % 2 == 0:
        return C.aim(item)
    cand = C.candidates(item)
    k = cand.index(C.aim(item))
    step = -1 if C.aim(item) < item["reference"] else 1
    return cand[k + step] if 0 <= k + step < len(cand) else cand[k - step]


def choose(item: dict, arm: str, seed: int, turn: int, past: list[dict], models: dict) -> tuple[int, dict]:
    if arm == "fixed_target":
        return C.aim(item), {}
    if arm == "dither":
        return dither_command(item, turn), {}
    s, g, left = C.scale(item), group_of(item), C.TURNS + 1 - turn
    ints = C.candidates(item)
    cand, ref = np.array(ints) / s, C.aim(item) / s
    state = lagged_state([r["y"] / s for r in past], C.LAG)
    if arm in ("kompas", "linear_enum"):
        m = model_from_dict(models["affine"][g])
        if arm == "kompas":
            i, _ = select_command(m, state, cand, ref, C.HORIZON)
            return ints[i], {"state": state.tolist()}
        i, per = first_of_best(-affine_sequence_costs(m.A, m.B, m.c, state, cand, ref, left), cand, ref)
        return ints[i], {"state": state.tolist(), "horizon": left}
    m, horizon = models["switched"][g], 1 if arm == "switch_h1" else left
    lo, hi = item["allowed"]
    mode = len(past) > 1 and past[-1]["text"] == past[-2]["text"]
    rng = np.random.default_rng(C.request_seed(seed, item["item_id"], turn, "scenarios"))
    p = hit_probabilities(m, tuple(state), past[-1]["command"] / s, mode, turn == 2, cand, (lo - 0.5) / s,
                          np.inf if hi is None else (hi + 0.5) / s, horizon, rng)
    i, per = first_of_best(p, cand, ref)
    return ints[i], {"state": state.tolist(), "horizon": horizon, "mode": mode, "p_hit": np.round(per, 4).tolist()}


def closed_loop(items: list[dict], arm: str, seed: int, generate, first: dict[str, dict], models: dict[int, dict],
                fold_of: dict[str, int]) -> list[dict]:
    past = {it["item_id"]: [make_row(it, arm, seed, 1, it["reference"], first[it["item_id"]])] for it in items}
    chats = {it["item_id"]: [*it["messages"], {"role": "assistant", "content": first[it["item_id"]]["text"]}]
             for it in items}
    for turn in range(2, C.TURNS + 1):
        active = [it for it in items if gap(it, past[it["item_id"]][-1]["y"]) > 0]
        if not active:
            break
        t0 = time.time()
        picks = [choose(it, arm, seed, turn, past[it["item_id"]], models[fold_of[it["prompt_key"]]]) for it in active]
        print(f"[{arm}] turn {turn}: {len(active)} active, commands in {time.time() - t0:.1f}s", flush=True)
        for it, (command, _) in zip(active, picks):
            chats[it["item_id"]].append(
                {"role": "user", "content": C.feedback(it, past[it["item_id"]][-1]["y"], command)})
        gens = generate([chats[it["item_id"]] for it in active],
                        [C.request_seed(seed, it["item_id"], turn) for it in active])
        for it, (command, extra), g in zip(active, picks, gens):
            chats[it["item_id"]].append({"role": "assistant", "content": g["text"]})
            past[it["item_id"]].append({**make_row(it, arm, seed, turn, command, g), **extra})
    rows = []
    for it in items:
        t = past[it["item_id"]]
        best = min(range(len(t)), key=lambda k: (gap(it, t[k]["y"]), k))
        rows += [{**r, "gap": gap(it, r["y"]), "delivered": k == best} for k, r in enumerate(t)]
    return rows


def prepare(items: list[dict], seed: int, excite_tag: str) -> tuple[list[dict], dict[int, dict], dict[str, int]]:
    path = C.run_dir(C.OUT_ROOT, excite_tag, "excite", seed % EXCITE_SEEDS) / "rows.jsonl"
    fold_of = folds(items)
    models = fold_models([json.loads(x) for x in path.open()], fold_of)
    return aim_all(items, models, fold_of), models, fold_of


def prepare_confirm(items: list[dict], seed: int, excite_tag: str) -> tuple[list[dict], dict[int, dict], dict[str, int]]:
    """One model fitted on every excite trajectory; refuses items that share a prompt with them."""
    if seed >= EXCITE_SEEDS:
        raise ValueError(f"the confirmation stage pairs seed {seed} with its own excite run; have 0..{EXCITE_SEEDS - 1}")
    path = C.run_dir(C.OUT_ROOT, excite_tag, "excite", seed) / "rows.jsonl"
    rows = [json.loads(x) for x in path.open()]
    shared = {r["prompt_key"] for r in rows} & {it["prompt_key"] for it in items}
    if shared:
        raise ValueError(f"{len(shared)} prompts were used to fit the models")
    models = {0: {"affine": fit_models(rows), "switched": fit_switched(switched_rows(rows))}}
    fold_of = {it["prompt_key"]: 0 for it in items}
    return aim_all(items, models, fold_of), models, fold_of


def aim_all(items: list[dict], models: dict[int, dict], fold_of: dict[str, int]) -> list[dict]:
    return [C.with_target(it, models[fold_of[it["prompt_key"]]]["affine"][group_of(it)]["residual_sd"]) for it in items]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["dev", "confirm"], default="dev")
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--excite-tag", required=True, help="tag of the stored v2.1 excite runs of the same model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--items", type=pathlib.Path, default=C.REPO / "datasets/ctrl_bench/v1/items.jsonl")
    ap.add_argument("--decoding", choices=sorted(C.DECODING), default="sample")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--out-root", type=pathlib.Path, default=C.OUT_ROOT)
    ap.add_argument("--dry-run", action="store_true", help="fit, and pick turn-2 commands on stored replies; no LLM, no files")
    args = ap.parse_args()
    for arm in args.arms:
        out = C.run_dir(args.out_root, args.tag, arm, args.seed)
        if out.exists():
            raise FileExistsError(f"{out} exists; outputs are never overwritten")
    split = "fit" if args.stage == "dev" else "eval"
    items = [it for it in C.load_items(args.items, None, None) if it["split"] == split]
    aimed, models, fold_of = (prepare if args.stage == "dev" else prepare_confirm)(items, args.seed, args.excite_tag)
    print(f"{len(items)} {split} prompts, arms {args.arms}: at most {len(items) * (1 + 4 * len(args.arms))} generations")
    if args.dry_run:
        if args.stage == "dev":
            path = C.run_dir(C.OUT_ROOT, args.excite_tag, "excite", args.seed % EXCITE_SEEDS) / "rows.jsonl"
            first = {r["item_id"]: r for r in map(json.loads, path.open()) if r["turn"] == 1}
        else:  # no stored replies: read the prompt itself as if it were turn 1
            first = {it["item_id"]: make_row(it, "dry", args.seed, 1, it["reference"],
                                             {"text": it["messages"][0]["content"], "tokens": 0, "cap_hit": False}) for it in aimed}
        active = [it for it in aimed if gap(it, first[it["item_id"]]["y"])]
        for arm in args.arms:
            t0 = time.time()
            for it in active:
                command, _ = choose(it, arm, args.seed, 2, [first[it["item_id"]]], models[fold_of[it["prompt_key"]]])
                C.feedback(it, first[it["item_id"]]["y"], command)
            print(f"[dry-run] {arm}: {len(active)} commands in {time.time() - t0:.1f}s")
        return
    generate = vllm_generator(args)
    gens = generate([it["messages"] for it in items], [C.request_seed(args.seed, it["item_id"], 1) for it in items])
    first = {it["item_id"]: g for it, g in zip(items, gens)}
    config = {"agent_model": args.agent_model, "decoding": C.DECODING[args.decoding], "turns": C.TURNS, "lag": C.LAG,
              "max_new_tokens": C.MAX_NEW_TOKENS, "enable_thinking": False, "items": str(args.items), "split": split,
              "folds": FOLDS if args.stage == "dev" else None, "excite_tag": args.excite_tag, "excite_seed": args.seed % EXCITE_SEEDS,
              "provenance": {**C.provenance(), "protocol": f"v3-{args.stage}"}}
    for arm in args.arms:
        rows = closed_loop(aimed, arm, args.seed, generate, first, models, fold_of)
        C.write_run(C.run_dir(args.out_root, args.tag, arm, args.seed), rows, {**config, "arm": arm, "seed": args.seed})


if __name__ == "__main__":
    main()
