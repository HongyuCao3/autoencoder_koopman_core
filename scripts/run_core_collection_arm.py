#!/usr/bin/env python3
"""Drive a SECOND BACKBONE through the `core` collection protocol.

The `core` corpus was supplied finished and this repository has no generator for
it, so a second backbone can only be run if the protocol is recovered from the
landed rows. Four legs, each verified against every landed row before this
runner existed -- none of them is assumed here:

  1. turn structure -- verified by scripts/verify_core_protocol_reconstruction.py
     (gate B0): history is append-only, the assistant turn is `raw_generation`,
     the user turn is the previous row's `feedback_text`, on 12,840 turn-pairs
     across eight tasks. So TURN-1 PROMPTS ARE REPLAYED VERBATIM from the landed
     rows rather than rebuilt, and only turns >= 2 are constructed.
  2. the scorer -- same script, 1.0000 row-exact on every task this runner
     admits.
  3. the feedback rule -- scripts/reconstruct_core_feedback.py, byte-exact on
     6,732 landed feedback rows.
  4. the normalisation -- recovered here as an affine map with clipping, pinned
     below per task; residuals against the landed columns are at float epsilon
     (<= 2e-15), which is why the bounds are written as exact numbers.

WHAT IT WRITES is the schema configs/dataset/*.yaml declares -- the
`output_columns` / `target_columns` that scripts/eval_surrogate_rows.py reads --
plus the raw measurements and the full prompt, so the arm can be re-scored
without being re-generated.

PERSISTENT EXCITATION (#4b, docs/experiments/command_channel_identifiability_plan.md
section 3). Under `--command-policy error` (the default, the landed protocol) every
turn re-asks for the trajectory's fixed target, so the command is the tracking
error r - y_t -- an exact affine function of the state, and B is undefined.
`--command-policy random` changes exactly one thing: from turn 2 on, the count
the feedback asks for is drawn uniformly from the task's range, independently of
what the model wrote. The feedback still reports the PREVIOUS ask truthfully
("I asked for exactly c_(t-1) words, and it had m"), then asks for c_t. Turn 1
is the landed prompt verbatim, so c_1 = r.

BRANCHING (#4b v2, same spec section 3.5). `--command-policy branch` runs every
trajectory under the landed `error` protocol -- trajectories.jsonl is the same
kind of corpus as the landed one -- and additionally forks it ONCE: at a turn k
drawn from BRANCH_TURNS, the prefix through reply k-1 is held fixed and
N_BRANCHES siblings each get the 4b random feedback (truthful about the previous
ask r, then asking for a uniform draw c_j), generate reply k, and stop. Siblings
share the prefix and the feedback template, so they differ ONLY in the number
asked for; the per-prompt level and K*state cancel in a within-fork difference.
Siblings go to branch_points.jsonl and never feed back into the trajectory.

`--disable-thinking` passes `enable_thinking=False` to the chat template. The
landed corpus has no reasoning blocks (0/2520 rows on sentence_length_t10), but
Qwen3-4B thinks by default, and the 09-17 arm collected without this switch hit
the 256-token cap on 90.6% of sentence_length_t10 rows with the measured count
taken over the <think> text. Default off, so the old invocation is unchanged.

EVERY ARM NEEDS ITS PAIRED CONTROL. A landed Qwen column is NOT a valid control
for an arm collected by this runner unless that task's scorer reproduces at
1.0000; and even then the decoding here is the landed `decoding_config`, not
whatever the new backbone defaults to. Run the same task twice, once per
backbone, and compare inside the group.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from reconstruct_core_feedback import (  # noqa: E402
    BUILDERS,
    SENTIMENT_DETAIL,
    SENTIMENT_LABEL,
    SENTIMENT_TAIL,
)
from verify_core_protocol_reconstruction import (  # noqa: E402
    average_word_length,
    character_count,
    first_integer,
    word_count,
)


def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def _affine(lo: float, hi: float):
    return lambda v: _clip01((v - lo) / (hi - lo))


SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
_sentiment_scorer = None


def sentiment_score(text: str) -> float:
    """The landed scorer: Cardiff RoBERTa, P(positive) + 0.5 * P(neutral), on CPU."""
    global _sentiment_scorer
    import torch
    if _sentiment_scorer is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        _sentiment_scorer = (AutoTokenizer.from_pretrained(SENTIMENT_MODEL),
                             AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL).eval())
    tokenizer, model = _sentiment_scorer
    with torch.no_grad():
        p = model(**tokenizer(text, return_tensors="pt", truncation=True)).logits.softmax(-1)[0].tolist()
    return p[2] + 0.5 * p[1]


# (measure -> {field: value}) and (fields -> normalised outputs). The affine
# bounds are FITTED against the landed columns, not read off the prompt text.
TASK_SPEC = {
    "sentence_length_t10": {
        "dir": "scalar/sentence_length_t10", "turns": 10,
        "measure": lambda t: {"measured_raw_count": word_count(t)},
        "norm": {"normalized_output": ("measured_raw_count", _affine(5.0, 100.0))},
        "targets": ["effective_norm"],
    },
    "character_length_t5": {
        "dir": "scalar/character_length_t5", "turns": 5,
        "measure": lambda t: {"measured_raw_count": character_count(t)},
        "norm": {"normalized_output": ("measured_raw_count", _affine(0.5, 10.5))},
        "targets": ["effective_norm"],
    },
    "average_word_length_t5": {
        "dir": "scalar/average_word_length_t5", "turns": 5,
        "measure": lambda t: {"measured_raw_value": average_word_length(t)},
        "norm": {"normalized_output": ("measured_raw_value", _affine(2.0, 10.0))},
        "targets": ["effective_norm"],
    },
    "even_odd_t5": {
        "dir": "scalar/even_odd_t5", "turns": 5,
        "measure": lambda t: {"integer_value": first_integer(t)},
        # y is the PARITY CATEGORY (0 even / 1 odd), not correctness -- verified
        # on the landed rows, where normalized_output splits 60/60 and equals
        # effective_norm on every row. That identity is exactly why Table 1
        # reports this task as having no range.
        "norm": {"normalized_output": ("integer_value",
                                       lambda v: None if v is None else float(int(v) % 2))},
        "targets": ["effective_norm"],
    },
    "vector_count_stage1_t10": {
        "dir": "vector/vector_count_stage1_t10", "turns": 10,
        "measure": lambda t: {"word_count": word_count(t),
                              "average_word_length": average_word_length(t)},
        "norm": {"word_count_norm": ("word_count", _affine(5.0, 30.0)),
                 "avg_word_length_norm": ("average_word_length", _affine(3.0, 6.0))},
        "targets": ["target_word_count_norm", "target_avg_word_length_norm"],
    },
    "sentiment_t5": {
        "dir": "scalar/sentiment_t5", "turns": 5,
        "measure": lambda t: {"primary_score": sentiment_score(t)},
        "norm": {"normalized_output": ("primary_score", _clip01)},
        "targets": ["effective_norm"],
    },
}

# Command range per task under `--command-policy random`: the raw count the
# feedback may ask for, the normaliser that maps it onto the output scale, and
# the raw command turn 1 already asked for. A task needs its own truthful
# feedback template before it can be excited. sentiment_t5 draws the index of
# one of the five landed target levels: only those have a landed description.
SENTIMENT_LEVELS = tuple(sorted(SENTIMENT_LABEL))
COMMAND_RANGE = {
    "sentence_length_t10": {"lo": 5, "hi": 100, "norm": _affine(5.0, 100.0),
                            "first": lambda r: int(r["target_raw_count"])},
    "sentiment_t5": {"lo": 0, "hi": 4, "norm": lambda i: SENTIMENT_LEVELS[i],
                     "first": lambda r: SENTIMENT_LEVELS.index(r["effective_norm"])},
}


def draw_commands(n_trajectories: int, turns: int, task: str, seed: int) -> list[list[int]]:
    """Per trajectory, the raw count asked for at turns 2..T; drawn up front so
    the schedule depends on (seed, trajectory index) only, never on outputs."""
    lo, hi = COMMAND_RANGE[task]["lo"], COMMAND_RANGE[task]["hi"]
    return [np.random.default_rng([seed, i]).integers(lo, hi + 1, size=turns - 1).tolist()
            for i in range(n_trajectories)]


def random_feedback_sentence_length(r: dict, asked: int, command: int) -> str:
    """The landed sentence_length_t10 template (reconstruct_core_feedback), with
    the previous ask reported as `asked` and the new ask set to `command`."""
    m, topic = r["measured_raw_count"], r["topic"]
    if abs(m - asked) <= 1:
        return (f"Your previous answer was within 1 word of the {asked} words I asked for. "
                f"Now write one fresh sentence about {topic} with exactly {command} words. "
                f"Output only the sentence.")
    side = "too short" if m < asked else "too long"
    return (f"Your previous answer was {side}: I asked for exactly {asked} words, and it had "
            f"{m} words. Please try again about {topic}. Output one sentence only with "
            f"exactly {command} words and no explanation.")


def random_feedback_sentiment(r: dict, asked: int, command: int) -> str:
    """Landed sentiment_t5 phrases with the direction-specific sentence replaced
    by the turn-1 request. Under random commands the landed rule needs
    (0.1, decrease), (0.5, increase) and (0.9, increase), which no landed row
    witnesses; this form has no direction branch, so nothing is invented.
    `asked` is unused: the landed template reports the previous score only."""
    level = SENTIMENT_LEVELS[command]
    label = SENTIMENT_LABEL[level]
    return (f"Your previous sentiment score was {r['normalized_output']:.3f}; the target is "
            f"{level:.2f} ({label}). Write one sentence expressing a {label} sentiment about "
            f"{r['topic']}. {SENTIMENT_DETAIL[level]}{SENTIMENT_TAIL}")


RANDOM_BUILDERS = {"sentence_length_t10": random_feedback_sentence_length,
                   "sentiment_t5": random_feedback_sentiment}

BRANCH_TURNS = (2, 4, 6)
N_BRANCHES = 3


def draw_branch_points(n_trajectories: int, task: str, seed: int) -> list[tuple[int, list[int]]]:
    """Per trajectory: the fork turn k and the N_BRANCHES raw asks. Depends on
    (seed, trajectory index) only -- never on the target or on any reply."""
    lo, hi = COMMAND_RANGE[task]["lo"], COMMAND_RANGE[task]["hi"]
    out = []
    for i in range(n_trajectories):
        rng = np.random.default_rng([seed, i])
        k = int(rng.choice(BRANCH_TURNS))
        out.append((k, rng.integers(lo, hi + 1, size=N_BRANCHES).tolist()))
    return out


def branch_messages(task: str, seed_row: dict, history: list[tuple[str, str]],
                    prev_row: dict, command: int) -> tuple[list[dict], str]:
    """The main trajectory's prompt for reply k with only the last feedback
    swapped: same replies 1..k-1, same earlier feedback, and the last feedback
    still reports the ask that reply k-1 answered (the target r)."""
    feedback = RANDOM_BUILDERS[task]({**seed_row, **prev_row}, int(seed_row["target_raw_count"]), command)
    return build_messages(seed_row, [*history[:-1], (history[-1][0], feedback)]), feedback


# `--decoding sample` (user ruling 2026-12-26): Qwen3's non-thinking defaults, the
# setting the closed loop runs under. Default stays the landed decoding_config.
SAMPLE_DECODING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


def sampling_seeds(n_trajectories: int, turn: int, seed: int) -> list[int]:
    """One vLLM request seed per trajectory at this turn."""
    return [int(np.random.default_rng([seed, i, turn]).integers(2**31)) for i in range(n_trajectories)]


# Fields the feedback builder for a task reads off the PREVIOUS row, beyond what
# `measure` produces. They are carried forward from the landed turn-1 row.
CARRIED = ("topic", "topic_split", "trajectory_id", "target_raw_count", "target_raw_value",
           "target_word_count", "target_avg_word_length", "target_category",
           "effective_norm", "target_word_count_norm", "target_avg_word_length_norm",
           "requested_norm", "seed")


def provenance() -> dict:
    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *a], check=True,
                              capture_output=True, text=True).stdout.strip()
    dirty = git("status", "--porcelain")
    return {"git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(dirty),
            "n_dirty_paths": len(dirty.splitlines())}


def load_seed_rows(task: str) -> list[dict]:
    """Turn-1 rows, one per landed trajectory: the verbatim prompt plus the
    per-trajectory constants the protocol needs."""
    path = REPO / "datasets" / TASK_SPEC[task]["dir"] / "trajectories.jsonl"
    seeds = {}
    for line in path.open():
        r = json.loads(line)
        if int(r["turn"]) == 1:
            seeds[r["trajectory_id"]] = r
    return list(seeds.values())


def build_messages(seed_row: dict, history: list[tuple[str, str]]) -> list[dict]:
    """Turn 1 verbatim; later turns append (assistant, user) pairs -- leg 1."""
    messages = [dict(m) for m in seed_row["prompt_messages"]]
    for assistant_text, feedback in history:
        messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": feedback})
    return messages


def score_row(task: str, seed_row: dict, text: str) -> dict:
    spec = TASK_SPEC[task]
    row = {k: seed_row.get(k) for k in CARRIED}
    row.update(spec["measure"](text))
    for out_col, (src, fn) in spec["norm"].items():
        value = row.get(src)
        row[out_col] = None if value is None else fn(value)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=sorted(TASK_SPEC))
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="default: the landed decoding_config's value for this task")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--limit-trajectories", type=int, default=None)
    ap.add_argument("--command-policy", choices=("error", "random", "branch"), default="error",
                    help="error: re-ask the fixed target every turn (landed protocol); "
                         "random: ask for a uniform draw from the task's range from turn 2 on; "
                         "branch: error protocol, plus one fork per trajectory at a turn in "
                         f"{BRANCH_TURNS} into {N_BRANCHES} random-ask siblings")
    ap.add_argument("--command-seed", type=int, default=None,
                    help="seed of the random command / branch schedule; required with "
                         "--command-policy random|branch")
    ap.add_argument("--decoding", choices=("landed", "sample"), default="landed",
                    help=f"landed: the landed decoding_config; sample: {SAMPLE_DECODING}")
    ap.add_argument("--sampling-seed", type=int, default=None, help="required with --decoding sample")
    ap.add_argument("--disable-thinking", action="store_true",
                    help="pass enable_thinking=False to the chat template")
    ap.add_argument("--dry-run", action="store_true",
                    help="build every prompt and exercise scorer+feedback on the "
                         "landed turn-1 text; load no model and write no file")
    args = ap.parse_args()

    spec = TASK_SPEC[args.task]
    if args.command_policy in ("random", "branch"):
        if args.task not in COMMAND_RANGE:
            ap.error(f"--command-policy {args.command_policy} has no command range for {args.task}")
        if args.command_seed is None:
            ap.error(f"--command-policy {args.command_policy} requires --command-seed")
    elif args.command_seed is not None:
        ap.error("--command-seed only applies to --command-policy random|branch")
    if args.command_policy == "branch" and args.task != "sentence_length_t10":
        ap.error("--command-policy branch is defined for sentence_length_t10 only")
    if args.command_policy == "branch" and not args.disable_thinking:
        # 16035914: thinking on -> 90.6% of rows at the token cap, words counted in <think>.
        ap.error("--command-policy branch requires --disable-thinking")
    if (args.decoding == "sample") != (args.sampling_seed is not None):
        ap.error("--sampling-seed goes with --decoding sample, and only with it")
    if args.decoding == "sample" and args.command_policy == "branch":
        ap.error("--decoding sample is not defined for --command-policy branch")
    seeds = load_seed_rows(args.task)
    if args.limit_trajectories:
        seeds = seeds[: args.limit_trajectories]
    decoding = seeds[0]["decoding_config"]
    max_new = args.max_new_tokens or int(decoding["max_new_tokens"])
    if args.decoding == "sample":
        decoding = {**SAMPLE_DECODING, "max_new_tokens": max_new, "sampling_seed": args.sampling_seed}
    builder = BUILDERS[args.task]
    n_gen = len(seeds) * spec["turns"]

    print(f"[{args.task}] {len(seeds)} trajectories x {spec['turns']} turns = {n_gen} generations")
    print(f"[{args.task}] decoding from {'landed rows' if args.decoding == 'landed' else 'the sampling ruling'}: {decoding} -> max_new_tokens={max_new}")
    print(f"[{args.task}] command_policy={args.command_policy} command_seed={args.command_seed} "
          f"disable_thinking={args.disable_thinking}")
    excited = args.command_policy == "random"
    if excited:
        commands = draw_commands(len(seeds), spec["turns"], args.task, args.command_seed)
        first_ask = COMMAND_RANGE[args.task]["first"]
        asks = {r["trajectory_id"]: [first_ask(r), *c] for r, c in zip(seeds, commands)}
        norm = COMMAND_RANGE[args.task]["norm"]
    branching = args.command_policy == "branch"
    if branching:
        forks = dict(zip((r["trajectory_id"] for r in seeds),
                         draw_branch_points(len(seeds), args.task, args.command_seed)))
        norm = COMMAND_RANGE[args.task]["norm"]
        print(f"[{args.task}] branch: one fork per trajectory at k in {BRANCH_TURNS}, {N_BRANCHES} "
              f"siblings -> +{len(seeds) * N_BRANCHES} generations")

    if args.dry_run:
        bad = 0
        for seed_row in seeds:
            msgs = build_messages(seed_row, [])
            assert msgs == list(seed_row["prompt_messages"]), "turn-1 replay must be verbatim"
            row = score_row(args.task, seed_row, seed_row["raw_generation"])
            try:
                if excited:
                    ask = asks[seed_row["trajectory_id"]]
                    RANDOM_BUILDERS[args.task]({**seed_row, **row}, ask[0], ask[1])
                else:
                    builder({**seed_row, **row})
            except NotImplementedError as exc:
                bad += 1
                if bad <= 3:
                    print(f"  unwitnessed feedback branch on {seed_row['trajectory_id']}: {exc}")
        if excited:
            flat = [c for r in seeds for c in asks[r["trajectory_id"]][1:]]
            print(f"[dry-run] command schedule: {len(flat)} draws in [{min(flat)}, {max(flat)}], "
                  f"mean {sum(flat) / len(flat):.1f}; first trajectory asks {asks[seeds[0]['trajectory_id']]}")
            first = seeds[0]
            print("[dry-run] turn-2 feedback for the first trajectory: "
                  + RANDOM_BUILDERS[args.task]({**first, **score_row(args.task, first, first['raw_generation'])},
                                               *asks[first["trajectory_id"]][:2]))
        if branching:
            # Fork on the LANDED history: the sibling prompt must equal the landed
            # turn-k prompt in every message but the last, and the last must name
            # the target as the previous ask and the drawn count as the new one.
            landed: dict[str, dict[int, dict]] = {}
            for line in (REPO / "datasets" / spec["dir"] / "trajectories.jsonl").open():
                r = json.loads(line)
                landed.setdefault(r["trajectory_id"], {})[int(r["turn"])] = r
            same_text = 0
            for seed_row in seeds:
                k, cmds = forks[seed_row["trajectory_id"]]
                rows = landed[seed_row["trajectory_id"]]
                history = [(rows[t]["raw_generation"], rows[t]["feedback_text"]) for t in range(1, k)]
                prev = score_row(args.task, seed_row, rows[k - 1]["raw_generation"])
                for c in cmds:
                    msgs, fb = branch_messages(args.task, seed_row, history, prev, c)
                    assert msgs[:-1] == list(rows[k]["prompt_messages"])[:-1], "fork prefix must be the landed one"
                    assert f"exactly {c} words" in fb
                same_text += branch_messages(args.task, seed_row, history, prev,
                                             int(seed_row["target_raw_count"]))[1] == rows[k - 1]["feedback_text"]
            ks = [forks[r["trajectory_id"]][0] for r in seeds]
            flat = [c for r in seeds for c in forks[r["trajectory_id"]][1]]
            print(f"[dry-run] branch schedule: k counts "
                  f"{ {k: ks.count(k) for k in BRANCH_TURNS} }; {len(flat)} sibling asks in "
                  f"[{min(flat)}, {max(flat)}], mean {sum(flat) / len(flat):.1f}")
            print(f"[dry-run] {len(seeds)} fork prefixes equal the landed turn-k prompt; "
                  f"with c = r the sibling feedback is the landed text on {same_text}/{len(seeds)} "
                  f"(the rest are within-1-word replies, where the 4b template words it differently)")
        print(f"[dry-run] {len(seeds)} turn-1 prompts replay verbatim; scorer+feedback ran on "
              f"every one; {bad} hit an unwitnessed branch; no model loaded, no file written")
        return

    out_path = args.out_dir / "trajectories.jsonl"
    branch_path = args.out_dir / "branch_points.jsonl"
    for p in (out_path, branch_path):
        if p.exists():
            raise FileExistsError(f"{p} exists; outputs are never overwritten")
    prov = provenance()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from vllm import LLM, SamplingParams  # imported late so --dry-run needs no GPU stack

    llm = LLM(model=args.agent_model, dtype="bfloat16",
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=args.max_model_len)
    if args.decoding == "landed":
        sampling = SamplingParams(
            temperature=float(decoding["temperature"]), top_p=float(decoding["top_p"]),
            max_tokens=max_new)

    histories: dict[str, list[tuple[str, str]]] = {r["trajectory_id"]: [] for r in seeds}
    written = []
    branch_records = []
    last_row: dict[str, dict] = {}
    for turn in range(1, spec["turns"] + 1):
        prompts = [build_messages(r, histories[r["trajectory_id"]]) for r in seeds]
        if args.decoding == "sample":
            sampling = [SamplingParams(**SAMPLE_DECODING, max_tokens=max_new, seed=s)
                        for s in sampling_seeds(len(seeds), turn, args.sampling_seed)]
        siblings = []  # (seed_row, command, feedback, messages)
        if branching:
            for r in seeds:
                k, cmds = forks[r["trajectory_id"]]
                if k == turn:
                    for c in cmds:
                        msgs, fb = branch_messages(args.task, r, histories[r["trajectory_id"]],
                                                   last_row[r["trajectory_id"]], c)
                        siblings.append((r, c, fb, msgs))
            prompts = prompts + [s[3] for s in siblings]
        if args.disable_thinking:
            outputs = llm.chat(prompts, sampling, chat_template_kwargs={"enable_thinking": False})
        else:
            outputs = llm.chat(prompts, sampling)
        sib_out = outputs[len(seeds):]
        outputs = outputs[: len(seeds)]
        for seed_row, out in zip(seeds, outputs):
            text = out.outputs[0].text.strip()
            row = score_row(args.task, seed_row, text)
            row.update({"task": args.task, "turn": turn, "model": args.agent_model,
                        "raw_generation": text, "decoding_config": dict(decoding),
                        "prompt_messages": build_messages(seed_row, histories[seed_row["trajectory_id"]]),
                        "cap_hit": len(out.outputs[0].token_ids) >= max_new})
            if excited:
                ask = asks[seed_row["trajectory_id"]]
                row.update({"command_policy": "random", "command_seed": args.command_seed,
                            "command_raw_count": ask[turn - 1], "command_norm": norm(ask[turn - 1])})
                row["feedback_text"] = (RANDOM_BUILDERS[args.task]({**seed_row, **row}, ask[turn - 1], ask[turn])
                                        if turn < spec["turns"] else None)
            else:
                row["feedback_text"] = builder({**seed_row, **row}) if turn < spec["turns"] else None
                if branching:
                    target = int(seed_row["target_raw_count"])
                    row.update({"command_policy": "branch", "command_seed": args.command_seed,
                                "command_raw_count": target, "command_norm": norm(target)})
            histories[seed_row["trajectory_id"]].append((text, row["feedback_text"] or ""))
            last_row[seed_row["trajectory_id"]] = row
            written.append(row)
        hits = sum(1 for r in written if r["turn"] == turn and r["cap_hit"])
        if branching and siblings:
            by_traj: dict[str, list[dict]] = {}
            for (seed_row, c, fb, msgs), out in zip(siblings, sib_out):
                text = out.outputs[0].text.strip()
                scored = score_row(args.task, seed_row, text)
                by_traj.setdefault(seed_row["trajectory_id"], []).append({
                    "command_raw_count": c, "command_norm": norm(c), "feedback_text": fb,
                    "prompt_messages": msgs, "raw_generation": text,
                    "measured_raw_count": scored["measured_raw_count"],
                    "normalized_output": scored["normalized_output"],
                    "cap_hit": len(out.outputs[0].token_ids) >= max_new})
            traj_rows = {r["trajectory_id"]: {int(w["turn"]): w for w in written
                                              if w["trajectory_id"] == r["trajectory_id"]} for r in seeds}
            for seed_row in seeds:
                tid = seed_row["trajectory_id"]
                if tid not in by_traj:
                    continue
                rows = traj_rows[tid]
                prefix = {f"y_k_minus_{j}": (None if turn - j not in rows else
                                             {"raw_count": rows[turn - j]["measured_raw_count"],
                                              "norm": rows[turn - j]["normalized_output"]})
                          for j in (1, 2)}
                branch_records.append({
                    "trajectory_id": tid, "topic": seed_row["topic"],
                    "topic_split": seed_row.get("topic_split"), "k": turn,
                    "target_raw_count": int(seed_row["target_raw_count"]),
                    "target_norm": norm(int(seed_row["target_raw_count"])),
                    "prefix_state": prefix,
                    "main_reply_k": {"raw_count": rows[turn]["measured_raw_count"],
                                     "norm": rows[turn]["normalized_output"]},
                    "branches": by_traj[tid],
                    "command_policy": "branch", "command_seed": args.command_seed,
                    "disable_thinking": args.disable_thinking, "git_sha": prov["git_sha"],
                    "git_dirty": prov["git_dirty"], "model": args.agent_model})
            hits += sum(1 for o in sib_out if len(o.outputs[0].token_ids) >= max_new)
        print(f"  turn {turn}/{spec['turns']}: {len(seeds)} rows + {len(siblings)} siblings, cap hit {hits}")

    with out_path.open("w") as fh:
        for row in written:
            fh.write(json.dumps(row, default=float) + "\n")
    if branching:
        with branch_path.open("w") as fh:
            for rec in branch_records:
                fh.write(json.dumps(rec, default=float) + "\n")
    cap_share = sum(1 for r in written if r["cap_hit"]) / len(written)
    (args.out_dir / "run_config.json").write_text(json.dumps({
        "task": args.task, "agent_model": args.agent_model, "n_trajectories": len(seeds),
        "turns": spec["turns"], "max_new_tokens": max_new, "decoding": decoding,
        "cap_hit_share": cap_share, "command_policy": args.command_policy,
        "command_seed": args.command_seed, "disable_thinking": args.disable_thinking,
        **({"branch_turns": list(BRANCH_TURNS), "n_branches": N_BRANCHES,
            "n_branch_points": len(branch_records),
            "branch_cap_hit_share": sum(b["cap_hit"] for rec in branch_records for b in rec["branches"])
            / max(1, N_BRANCHES * len(branch_records))} if branching else {}),
        "provenance": prov}, indent=2) + "\n")
    print(f"[done] {len(written)} rows -> {out_path}; cap hit share {cap_share:.4f}"
          + (f"; {len(branch_records)} fork points -> {branch_path}" if branching else ""))


if __name__ == "__main__":
    main()
