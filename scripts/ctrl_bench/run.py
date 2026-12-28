#!/usr/bin/env python3
"""ctrl_bench: the vLLM arms (docs/experiments/ctrl_bench_protocol_v2.md).

    base          one reply to the benchmark prompt
    fixed_target  turns 2..5 ask for the target
    random        turns 2..5 ask for a uniform draw from the candidate set
    calibrated    one command per prompt, held over turns 2..5: the H = 1 argmin at a
                  state already on the target. No reading moves it
    greedy_h1     argmin of the predicted cost, H = 1
    kompas        argmin of the predicted cost, H = 3
    excite        `random` on the fit prompts; K, B, b are fitted on it per (column, unit)
    tmpc / tmpc5  the released TMPC with the checker score as reward, 24 / 5 generations

The target is r, moved inside a one-sided limit by the residual sd of the excite
fit; every black-box arm steers to the same one. Turn 1 is the benchmark prompt in every arm (c_1 = r) and is generated once per
seed. excite must run in the same call as the black-box arms, or already be on
disk for the same model tag and seed. RE-Control is in re_control.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

import common as C  # noqa: E402
from checkers import measure, passed, reward  # noqa: E402
from koopman_ae.command_mpc import (fit_command_model, lagged_state, model_from_dict,  # noqa: E402
                                    model_to_dict, one_step_residual_sd, select_command)

BLACK_BOX = ("fixed_target", "random", "calibrated", "greedy_h1", "kompas")
ARMS = ("base", "excite", *BLACK_BOX, "tmpc", "tmpc5")
TMPC_SCHEDULE = {"tmpc": [8, 4, 4, 4, 4], "tmpc5": [2, 1, 1, 1]}


def group_of(item: dict) -> str:
    return f"{item['column']}/{item['unit']}"


def aimed(items: list[dict], models: dict) -> list[dict]:
    return [C.with_target(it, models[group_of(it)]["residual_sd"]) for it in items]


def make_row(item: dict, arm: str, seed: int, turn: int, command: int | None, gen: dict) -> dict:
    return {"item_id": item["item_id"], "prompt_key": item["prompt_key"], "column": item["column"],
            "unit": item["unit"], "arm": arm, "seed": seed, "turn": turn, "command": command,
            "reference": item["reference"], "target": C.aim(item), "y": measure(item, gen["text"]), "passed": passed(item, gen["text"]),
            "text": gen["text"], "n_tokens": gen["tokens"], "cap_hit": gen["cap_hit"]}


def choose(item: dict, arm: str, seed: int, turn: int, ys: list[int], models: dict | None) -> tuple[int, dict]:
    """Command for reply `turn` from the replies so far, plus what is needed to replay it offline."""
    cand = C.candidates(item)
    if arm == "fixed_target":
        return C.aim(item), {}
    if arm in ("random", "excite"):
        rng = np.random.default_rng(C.request_seed(seed, item["item_id"], turn, "command"))
        return int(rng.choice(cand)), {}
    s = C.scale(item)
    horizon = C.HORIZON if arm == "kompas" else 1
    seen = [C.aim(item)] if arm == "calibrated" else ys
    state = lagged_state([y / s for y in seen], C.LAG)
    i, costs = select_command(model_from_dict(models[group_of(item)]), state, [c / s for c in cand],
                              C.aim(item) / s, horizon)
    return cand[i], {"state": state.tolist(), "candidates": cand, "costs": costs, "horizon": horizon}


def closed_loop(items: list[dict], arm: str, seed: int, generate, first: dict[str, dict],
                models: dict | None) -> list[dict]:
    chats = {it["item_id"]: [*it["messages"], {"role": "assistant", "content": first[it["item_id"]]["text"]}]
             for it in items}
    ys = {it["item_id"]: [measure(it, first[it["item_id"]]["text"])] for it in items}
    rows = [make_row(it, arm, seed, 1, it["reference"], first[it["item_id"]]) for it in items]
    for turn in range(2, C.TURNS + 1):
        picks = [choose(it, arm, seed, turn, ys[it["item_id"]], models) for it in items]
        for it, (command, _) in zip(items, picks):
            chats[it["item_id"]].append(
                {"role": "user", "content": C.feedback(it, ys[it["item_id"]][-1], command)})
        gens = generate([chats[it["item_id"]] for it in items],
                        [C.request_seed(seed, it["item_id"], turn) for it in items])
        for it, (command, extra), g in zip(items, picks, gens):
            row = {**make_row(it, arm, seed, turn, command, g), **extra}
            chats[it["item_id"]].append({"role": "assistant", "content": g["text"]})
            ys[it["item_id"]].append(row["y"])
            rows.append(row)
    return rows


def fit_models(rows: list[dict]) -> dict:
    by_group: dict[str, dict[str, list[dict]]] = {}
    for r in rows:
        by_group.setdefault(group_of(r), {}).setdefault(r["item_id"], []).append(r)
    out = {}
    for group, trajectories in sorted(by_group.items()):
        data = []
        for traj in trajectories.values():
            traj = sorted(traj, key=lambda r: r["turn"])
            s = C.scale(traj[0])
            data.append(([r["y"] / s for r in traj], [r["command"] / s for r in traj]))
        model = fit_command_model(data, C.LAG, C.ALPHA)
        out[group] = {**model_to_dict(model), "residual_sd": one_step_residual_sd(model, data, C.LAG),
                      "n_trajectories": len(data)}
    return out


def tmpc_arm(items: list[dict], arm: str, seed: int, generate, reward_fn=reward, row_fn=make_row) -> list[dict]:
    """Released TMPC, unchanged, on our generator; reward = checker score. Reports its best generation."""
    sys.path.insert(0, str(C.EXTERNAL / "TMPC"))
    from tmpc.methods.tmpc import TMPC
    from tmpc.registry import config

    calls = [0]

    class Policy:
        system = "You are a helpful assistant."  # configs/experiments/main.yaml

        def generate(self, conversations, max_tokens=C.MAX_NEW_TOKENS):
            calls[0] += 1
            return generate(conversations, [C.request_seed(seed, arm, calls[0], i) for i in range(len(conversations))],
                            max_tokens)

    examples = [{"id": it["item_id"], "messages": it["messages"]} for it in items]
    owner = {id(e["messages"]): it for e, it in zip(examples, items)}

    class Reward:
        def score(self, conversations, responses):
            return [reward_fn(owner[id(c)], r) for c, r in zip(conversations, responses, strict=True)]

    cfg = config("methods", "tmpc")
    cfg.pop("type")
    cfg.update(seed=seed, schedule=TMPC_SCHEDULE[arm])
    records = TMPC(**cfg).run(examples, Policy(), Reward())
    rows = []
    for it, rec in zip(items, records):
        best = max(rec["generations"], key=lambda g: g["score"])
        best = {**best, "cap_hit": best["tokens"] >= C.MAX_NEW_TOKENS}
        rows.append({**row_fn(it, arm, seed, 1, None, best), "n_generations": len(rec["generations"]),
                     "generation_tokens": sum(g["tokens"] for g in rec["generations"]),
                     "aux_tokens": sum(rec["aux_tokens"].values()), "guidelines": rec["guidelines"]})
    return rows


def vllm_generator(args):
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.agent_model, dtype="bfloat16", max_model_len=C.MAX_MODEL_LEN,
              gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed)

    def generate(conversations, seeds, max_tokens=C.MAX_NEW_TOKENS):
        params = [SamplingParams(**C.DECODING[args.decoding], max_tokens=max_tokens, seed=s) for s in seeds]
        outs = llm.chat(conversations, params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        return [{"text": o.outputs[0].text.strip(), "tokens": len(o.outputs[0].token_ids),
                 "cap_hit": len(o.outputs[0].token_ids) >= max_tokens} for o in outs]
    return generate


def run(arms: list[str], items: list[dict], seed: int, generate, root: pathlib.Path, tag: str, config: dict) -> None:
    fit = [it for it in items if it["split"] == "fit"]
    held_out = [it for it in items if it["split"] == "eval"]
    first: dict[str, dict] = {}

    def first_replies(subset):
        todo = [it for it in subset if it["item_id"] not in first]
        gens = generate([it["messages"] for it in todo], [C.request_seed(seed, it["item_id"], 1) for it in todo])
        first.update({it["item_id"]: g for it, g in zip(todo, gens)})
        return first

    for arm in sorted(arms, key=ARMS.index):
        out = C.run_dir(root, tag, arm, seed)
        extra = {}
        if arm == "base":
            f = first_replies(held_out)
            rows = [make_row(it, arm, seed, 1, None, f[it["item_id"]]) for it in held_out]
        elif arm == "excite":
            rows = closed_loop(fit, arm, seed, generate, first_replies(fit), None)
        elif arm in BLACK_BOX:
            path = C.run_dir(root, tag, "excite", seed) / "command_models.json"
            models = json.loads(path.read_text())
            extra = {"command_models": str(path)}
            rows = closed_loop(aimed(held_out, models), arm, seed, generate, first_replies(held_out), models)
        else:
            rows = tmpc_arm(held_out, arm, seed, generate)
        C.write_run(out, rows, {**config, **extra, "arm": arm, "seed": seed})
        if arm == "excite":
            (out / "command_models.json").write_text(json.dumps(fit_models(rows), indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--tag", required=True, help="model tag in the output directory name")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--items", type=pathlib.Path, default=C.REPO / "datasets/ctrl_bench/v1/items.jsonl")
    ap.add_argument("--columns", nargs="+", default=None)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--decoding", choices=sorted(C.DECODING), default="sample")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80,
                    help="below 0.85: TMPC loads a 0.6B embedder beside the engine")
    ap.add_argument("--out-root", type=pathlib.Path, default=C.OUT_ROOT)
    ap.add_argument("--dry-run", action="store_true", help="build prompts and commands; no model, no files")
    args = ap.parse_args()

    items = C.load_items(args.items, args.columns, args.max_items)
    for arm in args.arms:
        out = C.run_dir(args.out_root, args.tag, arm, args.seed)
        if out.exists():
            raise FileExistsError(f"{out} exists; outputs are never overwritten")
    if set(BLACK_BOX) & set(args.arms) and "excite" not in args.arms:
        if not (C.run_dir(args.out_root, args.tag, "excite", args.seed) / "command_models.json").exists():
            ap.error("the black-box arms need the excite arm in this call or on disk")
    n = {s: sum(it["split"] == s for it in items) for s in ("fit", "eval")}
    gens = (n["fit"] * C.TURNS * ("excite" in args.arms)
            + n["eval"] * bool(set(args.arms) & {"base", *BLACK_BOX})
            + n["eval"] * (C.TURNS - 1) * len(set(args.arms) & set(BLACK_BOX))
            + n["eval"] * sum(sum(TMPC_SCHEDULE[a]) for a in TMPC_SCHEDULE if a in args.arms))
    print(f"{n['fit']} fit + {n['eval']} eval items, arms {args.arms}, {args.decoding}: {gens} generations "
          f"(+ TMPC guideline proposals)")
    if args.dry_run:
        for it in items:
            C.feedback(it, measure(it, it["messages"][0]["content"]), C.candidates(it)[-1])
        it = items[0]
        print(f"[dry-run] {it['item_id']}: r={it['reference']} allowed={it['allowed']} candidates={C.candidates(it)}")
        print("[dry-run] " + C.feedback(it, 7, C.candidates(it)[0]))
        print(f"[dry-run] checker, candidates and feedback ran on all {len(items)} items; no model, no files")
        return
    config = {"agent_model": args.agent_model, "decoding": C.DECODING[args.decoding], "turns": C.TURNS, "lag": C.LAG,
              "horizon": C.HORIZON, "max_new_tokens": C.MAX_NEW_TOKENS, "enable_thinking": False,
              "items": str(args.items), "columns": args.columns, "max_items": args.max_items, "n_items": n,
              "provenance": C.provenance()}
    run(args.arms, items, args.seed, vllm_generator(args), args.out_root, args.tag, config)


if __name__ == "__main__":
    main()
