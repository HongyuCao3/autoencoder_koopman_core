#!/usr/bin/env python3
"""ctrl_bench protocol v5: "at least N unique words", and which quantity to command.

    excite        one channel and one level at random per turn, on the fit prompts
    fixed_target  asks for the target number of unique words every turn
    longer        asks for 1.5 times the current number of words; no model
    ratio         asks for words scaled by target / reading, at most 4 times; no model
    narrow        fitted model, unique-words channel, target +/- 40% (the v3 range)
    wide          fitted model, unique-words channel, 0.7 to 4 times the reading
    channel       fitted model, both channels, 0.7 to 4 times the reading

Every arm reads both counts, in the same sentence, and shares turn 1, sampling seeds, the five-reply
budget, stopping and delivery. The three model arms share one fit and differ in their candidates only.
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
from ifbench.instructions_util import count_words  # noqa: E402
from koopman_ae.switched_koopman import fit_huber  # noqa: E402
from run import vllm_generator  # noqa: E402
from run_v3 import gap  # noqa: E402

ARMS = ("excite", "fixed_target", "longer", "ratio", "narrow", "wide", "channel")
ITEMS = C.REPO / "datasets/ctrl_bench/v5_unique/items.jsonl"
UNIT = ("unique words", "words in total")  # channel 0, channel 1
RATIOS = np.geomspace(0.7, 4.0, 9)
EFFORT = 0.01


def feedback(y: list[int], channel: int, command: int) -> str:
    return (f"Your previous response had {y[0]} {UNIT[0]} and {y[1]} {UNIT[1]}. Rewrite it so that it has exactly {command} "
            f"{UNIT[channel]}. Keep following every other requirement of the original request. Output only the response.")


def make_row(item: dict, arm: str, seed: int, turn: int, action: tuple[int, int] | None, gen: dict) -> dict:
    y = [measure(item, gen["text"]), count_words(gen["text"])]
    return {"item_id": item["item_id"], "prompt_key": item["prompt_key"], "arm": arm, "seed": seed, "turn": turn,
            "channel": action and action[0], "command": action and action[1], "y": y, "reference": item["reference"],
            "target": C.aim(item), "gap": gap(item, y[0]), "passed": passed(item, gen["text"]), "text": gen["text"],
            "n_tokens": gen["tokens"], "cap_hit": gen["cap_hit"]}


def features(now, before, channel: int, command: float) -> list[float]:
    """[log readings, previous log readings, a_unique, a_words, 1 if words channel, 1]."""
    x, x0 = np.log(np.maximum(now, 1)), np.log(np.maximum(before, 1))
    a = float(np.log(command) - x[channel])
    return [*x, *x0, a * (channel == 0), a * (channel == 1), float(channel == 1), 1.0]


def fit(rows: list[dict]) -> dict:
    """Rewritten replies only. theta: 8 features -> next (log unique, log words)."""
    by: dict = collections.defaultdict(dict)
    for r in rows:
        by[r["item_id"]][r["turn"]] = r
    X, Y = [], []
    for t in by.values():
        for k in range(2, max(t) + 1):
            p, q = t[k - 1], t[k]
            if p["text"] != q["text"] and min(p["y"] + q["y"]) > 0:
                X.append(features(p["y"], t.get(k - 2, p)["y"], q["channel"], q["command"]))
                Y.append(np.log(q["y"]))
    X, Y = np.array(X), np.array(Y)
    if len(X) < 40 or np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(f"{len(X)} rewritten replies do not identify both channels")
    theta = np.column_stack([fit_huber(X, Y[:, k])[0] for k in range(2)])
    res = Y - X @ theta
    return {"theta": theta, "residual_sd": np.sqrt((res ** 2).sum(0) / (len(X) - X.shape[1])).tolist(), "n_rewritten": len(X),
            "copied_share": 1 - len(X) / (4 * len(by))}


def multiples(reading: int) -> list[int]:
    return sorted({max(1, int(round(reading * r))) for r in RATIOS})


def choose(item: dict, arm: str, seed: int, turn: int, past: list[dict], model: dict | None) -> tuple[int, int]:
    y = [max(v, 1) for v in past[-1]["y"]]
    if arm == "fixed_target":
        return 0, C.aim(item)
    if arm == "longer":
        return 1, int(round(1.5 * y[1]))
    if arm == "ratio":
        return 1, int(round(y[1] * min(C.aim(item) / y[0], RATIOS[-1])))
    if arm == "excite":
        rng = np.random.default_rng(C.request_seed(seed, item["item_id"], turn, "command"))
        channel = int(rng.integers(2))
        return channel, int(rng.choice(multiples(y[channel])))
    options = {"narrow": [(0, c) for c in C.candidates(item)], "wide": [(0, c) for c in multiples(y[0])],
               "channel": [(k, c) for k in (0, 1) for c in multiples(y[k])]}[arm]
    F = np.array([features(y, past[-2]["y"] if len(past) > 1 else y, k, c) for k, c in options])
    cost = (F @ model["theta"][:, 0] - np.log(C.aim(item))) ** 2 + EFFORT * (F[:, 4] + F[:, 5]) ** 2
    return options[int(np.argmin(cost))]


def closed_loop(items: list[dict], arm: str, seed: int, generate, first: dict[str, dict], model: dict | None) -> list[dict]:
    past = {it["item_id"]: [make_row(it, arm, seed, 1, None, first[it["item_id"]])] for it in items}
    chats = {it["item_id"]: [*it["messages"], {"role": "assistant", "content": first[it["item_id"]]["text"]}] for it in items}
    for turn in range(2, C.TURNS + 1):
        active = [it for it in items if arm == "excite" or not past[it["item_id"]][-1]["passed"]]
        if not active:
            break
        picks = [choose(it, arm, seed, turn, past[it["item_id"]], model) for it in active]
        for it, action in zip(active, picks):
            chats[it["item_id"]].append({"role": "user", "content": feedback(past[it["item_id"]][-1]["y"], *action)})
        gens = generate([chats[it["item_id"]] for it in active], [C.request_seed(seed, it["item_id"], turn) for it in active])
        for it, action, g in zip(active, picks, gens):
            chats[it["item_id"]].append({"role": "assistant", "content": g["text"]})
            past[it["item_id"]].append(make_row(it, arm, seed, turn, action, g))
    rows = []
    for t in past.values():
        best = min(range(len(t)), key=lambda k: (not t[k]["passed"], t[k]["gap"], k))
        rows += [{**r, "delivered": k == best} for k, r in enumerate(t)]
    return rows


def first_replies(items: list[dict], seed: int, generate) -> dict[str, dict]:
    gens = generate([it["messages"] for it in items], [C.request_seed(seed, it["item_id"], 1) for it in items])
    return {it["item_id"]: g for it, g in zip(items, gens)}


def fake_generator(seed: int, gain=(0.25, 0.6)):
    """A stand-in that moves its length by gain[channel] of the log request; words are drawn so repeats grow with length."""
    rng = np.random.default_rng(seed)

    def generate(chats, seeds, max_tokens=None):
        out = []
        for c in chats:
            ask, n = c[-1]["content"], 300
            if "Your previous response had" in ask:
                w = [int(x) for x in ask.replace(".", " ").split() if x.isdigit()]
                k = 1 if ask.split("exactly ")[1].split(".")[0].endswith(UNIT[1]) else 0
                n = int(np.clip(w[1] * np.exp(gain[k] * np.log(w[2] / w[k]) + rng.normal(0, 0.1)), 20, 1500))
            out.append({"text": " ".join(f"w{min(int(v), 2000)}" for v in rng.zipf(1.3, n)), "tokens": n, "cap_hit": False})
        return out
    return generate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--tag", required=True, help="excite is stored under v5_<tag>, the other arms under v5<split>_<tag>")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--decoding", choices=sorted(C.DECODING), default="sample")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--out-root", type=pathlib.Path, default=C.OUT_ROOT)
    ap.add_argument("--dry-run", action="store_true", help="every arm on a fake generator; no LLM, no files")
    args = ap.parse_args()
    items = C.load_items(ITEMS, None, None)
    fit_items, held = ([it for it in items if it["split"] == s] for s in ("fit", args.split))
    excite_dir = C.run_dir(args.out_root, f"v5_{args.tag}", "excite", args.seed)
    outs = {a: excite_dir if a == "excite" else C.run_dir(args.out_root, f"v5{args.split}_{args.tag}", a, args.seed) for a in args.arms}
    for out in outs.values():
        if out.exists():
            raise FileExistsError(f"{out} exists; outputs are never overwritten")
    if "excite" not in args.arms and not (excite_dir / "rows.jsonl").exists():
        ap.error(f"{excite_dir} is missing: run the excite arm first")
    closed = [a for a in ARMS[1:] if a in args.arms]
    print(f"{len(fit_items)} fit + {len(held)} {args.split} prompts, arms {args.arms}: at most "
          f"{len(fit_items) * C.TURNS * ('excite' in args.arms) + len(held) * (bool(closed) + 4 * len(closed))} generations")
    config = {"agent_model": args.agent_model, "decoding": C.DECODING[args.decoding], "turns": C.TURNS, "max_new_tokens": C.MAX_NEW_TOKENS,
              "enable_thinking": False, "items": str(ITEMS), "excite": str(excite_dir), "ratios": RATIOS.tolist(), "effort": EFFORT,
              "provenance": {**C.provenance(), "protocol": "v5"}}
    generate = fake_generator(args.seed) if args.dry_run else vllm_generator(args)

    def save(arm: str, rows: list[dict]) -> None:
        if args.dry_run:
            print(f"[dry-run] {arm}: {len(rows)} replies, pass {np.mean([r['passed'] for r in rows if r['delivered']]):.3f}")
        else:
            C.write_run(outs[arm], rows, {**config, "split": "fit" if arm == "excite" else args.split, "arm": arm, "seed": args.seed})

    if "excite" in args.arms:
        rows = closed_loop(fit_items, "excite", args.seed, generate, first_replies(fit_items, args.seed, generate), None)
        save("excite", rows)
    else:
        rows = [json.loads(x) for x in (excite_dir / "rows.jsonl").open()]
    if {r["prompt_key"] for r in rows} & {it["prompt_key"] for it in held}:
        raise ValueError("controlled prompts were used to fit the model")
    model = fit(rows)
    summary = {**model, "theta": model["theta"].tolist(), "B_unique": model["theta"][4].tolist(), "B_words": model["theta"][5].tolist()}
    print("[fit] effect on (log unique, log words): unique channel", np.round(summary["B_unique"], 2), "words channel",
          np.round(summary["B_words"], 2), "residual sd", np.round(model["residual_sd"], 3), "copied", round(model["copied_share"], 2), flush=True)
    if "excite" in args.arms and not args.dry_run:
        (excite_dir / "fit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    aimed = [C.with_target(it, model["residual_sd"][0]) for it in held]
    first = first_replies(aimed, args.seed, generate) if closed else {}
    for arm in closed:
        save(arm, closed_loop(aimed, arm, args.seed, generate, first, model))


if __name__ == "__main__":
    main()
