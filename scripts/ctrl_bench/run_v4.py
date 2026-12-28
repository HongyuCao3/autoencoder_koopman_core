#!/usr/bin/env python3
"""ctrl_bench protocol v4: two count constraints on one reply.

    excite        random command pairs on the fit prompts; every model is fitted on it
    fixed_target  asks for both targets every turn
    dither        both targets, both neighbouring candidates, both targets, ...; no model
    kompas2       the paper's controller with two readings: affine model, held command, H = 3
    decoupled     two scalar copy-mode models, each picking its own command
    joint         one copy-mode model of both readings, picking the pair
    tmpc5         the released TMPC with this protocol's score as reward, 5 generations

Every closed-loop arm sees the same readings, targets, candidates, sentence,
sampling seeds and at most five replies; only the numbers asked for differ.
Every arm, tmpc5 included, delivers the reply with the best `score`, earliest on ties.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

import common as C  # noqa: E402
from checkers import measure, passed  # noqa: E402
from koopman_ae.core import AugmentedKoopmanModel  # noqa: E402
from koopman_ae.joint_koopman import best_command, command_grid, fit_joint  # noqa: E402
from koopman_ae.switched_koopman import first_of_best, fit_switched, hit_probabilities  # noqa: E402
from run import tmpc_arm, vllm_generator  # noqa: E402
from run_v3 import dither_command, gap  # noqa: E402

CLOSED = ("fixed_target", "dither", "kompas2", "decoupled", "joint")
ARMS = ("excite", *CLOSED, "tmpc5")
ITEMS = C.REPO / "datasets/ctrl_bench/v4_pairs/items.jsonl"


def read(item: dict, text: str) -> list[int]:
    return [measure(p, text) for p in item["parts"]]


def score(item: dict, ys: list[int]) -> float:
    """1 when both readings are admissible, minus the mean relative distance to the two ranges."""
    gaps = [gap(p, y) for p, y in zip(item["parts"], ys)]
    return float(not any(gaps)) - float(np.mean([min(g / C.scale(p), 1.0) for g, p in zip(gaps, item["parts"])]))


def feedback(item: dict, ys: list[int], commands: list[int]) -> str:
    def count(n: int, p: dict) -> str:
        return f"{n} {p['unit'] if n == 1 else C.PLURAL[p['unit']]}"
    a, b = item["parts"]
    return (f"Your previous response had {count(ys[0], a)} and {count(ys[1], b)}. Rewrite it so that it has exactly "
            f"{count(commands[0], a)} and exactly {count(commands[1], b)}. Keep following every other requirement of "
            "the original request. Output only the response.")


def make_row(item: dict, arm: str, seed: int, turn: int, commands: list[int] | None, gen: dict) -> dict:
    ys = read(item, gen["text"])
    each = [passed(p, gen["text"]) for p in item["parts"]]
    return {"item_id": item["item_id"], "prompt_key": item["prompt_key"], "column": item["column"], "arm": arm,
            "seed": seed, "turn": turn, "command": commands, "y": ys, "reference": [p["reference"] for p in item["parts"]],
            "target": [C.aim(p) for p in item["parts"]], "passed": all(each), "passed_each": each, "score": score(item, ys),
            "text": gen["text"], "n_tokens": gen["tokens"], "cap_hit": gen["cap_hit"]}


def transitions(rows: list[dict]) -> list[dict]:
    """Scaled one-step transitions of the excite run, copies labelled from the text."""
    by: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for r in rows:
        by[r["item_id"]][r["turn"]] = r
    out = []
    for t in by.values():
        s = np.maximum(t[1]["reference"], 1)
        for k in range(1, max(t)):
            p, q, before = t[k], t[k + 1], t.get(k - 1)
            v = {"y": p["y"], "y_prev": (before or p)["y"], "c": q["command"], "c_prev": p["command"], "y_next": q["y"]}
            out.append({**{n: (np.array(x) / s).tolist() for n, x in v.items()}, "group": p["column"], "first": k == 1,
                        "mode": bool(before) and before["text"] == p["text"], "copied": p["text"] == q["text"]})
    return out


def fit_affine(rows: list[dict]) -> dict[str, dict]:
    """The paper's model on all transitions, copies included, plus each reading's one-step residual sd."""
    out = {}
    for g in sorted({r["group"] for r in rows}):
        mine = [r for r in rows if r["group"] == g]
        Z, U, Y = (np.array([r[a] + r[b] if b else r[a] for r in mine]) for a, b in (("y", "y_prev"), ("c", ""), ("y_next", "y")))
        m = AugmentedKoopmanModel(output_dim=2, alpha=C.ALPHA).fit(Z, U, Y)
        res = (Y - (Z @ m.A.T + U @ m.B.T + m.c))[:, :2]
        out[g] = {"model": m, "residual_sd": np.sqrt((res ** 2).sum(0) / (len(res) - 7)).tolist()}
    return out


def fit_all(excite: list[dict]) -> dict:
    rows = transitions(excite)
    each = [fit_switched([{**r, **{n: r[n][k] for n in ("y", "y_prev", "c", "c_prev", "y_next")}} for r in rows])
            for k in range(2)]
    return {"affine": fit_affine(rows), "each": each, "joint": fit_joint(rows)}


def aim_all(items: list[dict], models: dict) -> list[dict]:
    return [{**it, "parts": [C.with_target(p, sd) for p, sd in
                             zip(it["parts"], models["affine"][it["column"]]["residual_sd"])]} for it in items]


def choose(item: dict, arm: str, seed: int, turn: int, past: list[dict], models: dict | None) -> tuple[list[int], dict]:
    parts = item["parts"]
    if arm == "fixed_target":
        return [C.aim(p) for p in parts], {}
    if arm == "dither":
        return [dither_command(p, turn) for p in parts], {}
    ints = [C.candidates(p) for p in parts]
    if arm == "excite":
        rng = np.random.default_rng(C.request_seed(seed, item["item_id"], turn, "command"))
        return [int(rng.choice(c)) for c in ints], {}
    s = np.array([C.scale(p) for p in parts], float)
    now, before = (np.array(r["y"]) / s for r in (past[-1], past[-2] if len(past) > 1 else past[-1]))
    target, c_prev = np.array([C.aim(p) for p in parts]) / s, np.array(past[-1]["command"]) / s
    mode, state = len(past) > 1 and past[-1]["text"] == past[-2]["text"], np.concatenate([now, before])
    lo = np.array([p["allowed"][0] - 0.5 for p in parts]) / s
    hi = np.array([np.inf if p["allowed"][1] is None else p["allowed"][1] + 0.5 for p in parts]) / s
    if arm == "decoupled":
        out, best = [], []
        for k in range(2):
            cand = np.array(ints[k]) / s[k]
            p = hit_probabilities(models["each"][k][item["column"]], (now[k], before[k]), c_prev[k], mode, turn == 2, cand,
                                  lo[k], hi[k], 1, None)
            i, _ = first_of_best(p, cand, target[k])
            out.append(ints[k][i])
            best.append(float(p[i]))
        return out, {"p_hit": best}
    pairs = command_grid(ints)
    if arm == "kompas2":
        m = models["affine"][item["column"]]["model"]
        value = np.array([-np.sum((m.rollout(state, c, C.HORIZON)[1][1:, :2] - target) ** 2) for c in pairs / s])
    else:
        value = models["joint"][item["column"]].hit_probability(pairs / s, state, c_prev, mode, turn == 2, lo, hi)
    i = best_command(value, pairs / s, target)
    return [int(v) for v in pairs[i]], {"value": float(value[i])}


def closed_loop(items: list[dict], arm: str, seed: int, generate, first: dict[str, dict], models: dict | None) -> list[dict]:
    past = {it["item_id"]: [make_row(it, arm, seed, 1, [p["reference"] for p in it["parts"]], first[it["item_id"]])]
            for it in items}
    chats = {it["item_id"]: [*it["messages"], {"role": "assistant", "content": first[it["item_id"]]["text"]}] for it in items}
    for turn in range(2, C.TURNS + 1):
        active = [it for it in items if arm == "excite" or past[it["item_id"]][-1]["score"] < 1]
        if not active:
            break
        picks = [choose(it, arm, seed, turn, past[it["item_id"]], models) for it in active]
        for it, (command, _) in zip(active, picks):
            chats[it["item_id"]].append({"role": "user", "content": feedback(it, past[it["item_id"]][-1]["y"], command)})
        gens = generate([chats[it["item_id"]] for it in active], [C.request_seed(seed, it["item_id"], turn) for it in active])
        for it, (command, extra), g in zip(active, picks, gens):
            chats[it["item_id"]].append({"role": "assistant", "content": g["text"]})
            past[it["item_id"]].append({**make_row(it, arm, seed, turn, command, g), **extra})
    rows = []
    for t in past.values():
        best = max(range(len(t)), key=lambda k: (t[k]["score"], -k))
        rows += [{**r, "delivered": k == best} for k, r in enumerate(t)]
    return rows


def first_replies(items: list[dict], seed: int, generate) -> dict[str, dict]:
    gens = generate([it["messages"] for it in items], [C.request_seed(seed, it["item_id"], 1) for it in items])
    return {it["item_id"]: g for it, g in zip(items, gens)}


def load_excite(path: pathlib.Path, controlled: list[dict]) -> dict:
    rows = [json.loads(x) for x in path.open()]
    shared = {r["prompt_key"] for r in rows} & {it["prompt_key"] for it in controlled}
    if shared:
        raise ValueError(f"{len(shared)} controlled prompts were used to fit the models")
    return fit_all(rows)


def dump(models: dict) -> dict:
    """What the fit found, for the results page: B[i][j] is the effect of command j on reading i."""
    return {g: {"B_joint": models["joint"][g].B.tolist(), "B_affine": a["model"].B[:2].tolist(), "residual_sd": a["residual_sd"],
                "residual_corr": float(np.corrcoef(models["joint"][g].residuals.T)[0, 1]),
                "n_rewritten": len(models["joint"][g].residuals)} for g, a in models["affine"].items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--tag", required=True, help="model tag; excite is stored under v4_<tag>, the other arms under v4<split>_<tag>")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    ap.add_argument("--decoding", choices=sorted(C.DECODING), default="sample")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80, help="TMPC loads a 0.6B embedder beside the engine")
    ap.add_argument("--out-root", type=pathlib.Path, default=C.OUT_ROOT)
    ap.add_argument("--dry-run", action="store_true", help="fit on fake replies and pick every command; no LLM, no files")
    args = ap.parse_args()
    items = C.load_items(ITEMS, None, None)
    fit, held = ([it for it in items if it["split"] == s] for s in ("fit", args.split))
    excite_dir = C.run_dir(args.out_root, f"v4_{args.tag}", "excite", args.seed)
    outs = {a: excite_dir if a == "excite" else C.run_dir(args.out_root, f"v4{args.split}_{args.tag}", a, args.seed) for a in args.arms}
    for out in outs.values():
        if out.exists():
            raise FileExistsError(f"{out} exists; outputs are never overwritten")
    if "excite" not in args.arms and not args.dry_run and not (excite_dir / "rows.jsonl").exists():
        ap.error(f"{excite_dir} is missing: run the excite arm first")
    n_closed = len(set(args.arms) & set(CLOSED))
    most = len(fit) * C.TURNS * ("excite" in args.arms) + len(held) * (bool(n_closed) + 4 * n_closed + 5 * ("tmpc5" in args.arms))
    print(f"{len(fit)} fit + {len(held)} {args.split} prompts, arms {args.arms}: at most {most} generations")
    config = {"agent_model": args.agent_model, "decoding": C.DECODING[args.decoding], "turns": C.TURNS, "lag": C.LAG,
              "max_new_tokens": C.MAX_NEW_TOKENS, "enable_thinking": False, "items": str(ITEMS), "excite": str(excite_dir),
              "provenance": {**C.provenance(), "protocol": "v4"}}
    generate = fake_generator(args.seed) if args.dry_run else vllm_generator(args)

    def save(arm: str, rows: list[dict]) -> None:
        if args.dry_run:
            last = [r for r in rows if r.get("delivered", True)]
            print(f"[dry-run] {arm}: {len(rows)} replies, {len(last)} delivered")
        else:
            C.write_run(outs[arm], rows, {**config, "split": "fit" if arm == "excite" else args.split, "arm": arm, "seed": args.seed})

    models = None
    if "excite" in args.arms or args.dry_run:
        rows = closed_loop(fit, "excite", args.seed, generate, first_replies(fit, args.seed, generate), None)
        save("excite", rows)
        models = fit_all(rows)
    if not args.dry_run:
        models = load_excite(excite_dir / "rows.jsonl", held)
        summary = json.dumps(dump(models), indent=2)
        print(summary, flush=True)
        if "excite" in args.arms:
            (excite_dir / "fit_summary.json").write_text(summary + "\n")
    aimed = aim_all(held, models)
    first = first_replies(aimed, args.seed, generate) if n_closed else {}
    for arm in (a for a in CLOSED if a in args.arms):
        save(arm, closed_loop(aimed, arm, args.seed, generate, first, models))
    if "tmpc5" in args.arms and not args.dry_run:
        save("tmpc5", [{**r, "delivered": True} for r in tmpc_arm(
            aimed, "tmpc5", args.seed, generate, reward_fn=lambda it, text: score(it, read(it, text)), row_fn=make_row)])


def fake_generator(seed: int):
    rng = np.random.default_rng(seed)

    def generate(chats, seeds, max_tokens=None):
        out = []
        for _ in chats:
            n = int(rng.integers(60, 700))
            words = [f"w{int(k)}" + ("." if rng.random() < 0.07 else "") for k in rng.integers(0, 400, n)]
            out.append({"text": " ".join(words), "tokens": n, "cap_hit": False})
        return out
    return generate


if __name__ == "__main__":
    main()
