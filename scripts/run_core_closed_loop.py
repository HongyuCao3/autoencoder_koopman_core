#!/usr/bin/env python3
"""E3b: closed loop on `core` with the command channel identified.

Spec: docs/experiments/tmlr_identifiability_robustness_plan.md section 2 (E3b),
decoding ruling 2026-12-26 (sampling, seeds 0/1/2). Arms on the test prompts:

    fixed_target  every turn asks for the target r
    error         the landed protocol: the hand-written static feedback
    greedy_h1     argmin of the predicted cost, H = 1
    kompas        argmin of the predicted cost at Table 1's horizon
    calibrated    (on request) one command per prompt, held over all turns: the
                  one-step argmin at a state already sitting on r. The fitted model
                  sets it, no reading does, so greedy_h1 minus calibrated is what
                  feedback adds over a calibrated schedule

Every arm but `error` shares the 4b feedback template and differ only
in the number asked for. K, B, b are fitted on the sampled excitation arm of the
same seed, train and validation prompts only. The controller is
koopman_ae.command_mpc, the one ctrl_bench uses.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]

from koopman_ae.command_mpc import (fit_command_model, lagged_state, model_to_dict,  # noqa: E402
                                    select_command)
from run_core_collection_arm import (BUILDERS, COMMAND_RANGE, RANDOM_BUILDERS, SAMPLE_DECODING,  # noqa: E402
                                     TASK_SPEC, build_messages, load_seed_rows, provenance, sampling_seeds, score_row)

DEFAULT_ARMS = ("fixed_target", "error", "greedy_h1", "kompas")
ARMS = (*DEFAULT_ARMS, "calibrated")
TASKS = {"sentence_length_t10": {"lag": 3, "horizon": 6, "short": "sentence_length"},
         "sentiment_t5": {"lag": 1, "horizon": 3, "short": "sentiment"}}
OUT = REPO / "persona_drift_control/outputs"


def excitation_path(task: str, seed: int) -> pathlib.Path:
    return OUT / f"core_excite_sampled_{TASKS[task]['short']}_{seed}" / "trajectories.jsonl"


def fit_on_excitation(rows: list[dict], lag: int):
    by_traj: dict[str, list[dict]] = {}
    for r in rows:
        if r["topic_split"] != "test":
            by_traj.setdefault(r["trajectory_id"], []).append(r)
    data = []
    for traj in by_traj.values():
        traj.sort(key=lambda r: r["turn"])
        data.append(([r["normalized_output"] for r in traj], [r["command_norm"] for r in traj]))
    return fit_command_model(data, lag)


def run_arm(task: str, arm: str, seeds: list[dict], model, sampling_seed: int, generate) -> list[dict]:
    spec, cfg, rng = TASK_SPEC[task], TASKS[task], COMMAND_RANGE[task]
    raw = list(range(rng["lo"], rng["hi"] + 1))
    grid = [rng["norm"](c) for c in raw]
    histories = {r["trajectory_id"]: [] for r in seeds}
    ys = {r["trajectory_id"]: [] for r in seeds}
    ask = {r["trajectory_id"]: rng["first"](r) for r in seeds}
    rows = []
    for turn in range(1, spec["turns"] + 1):
        texts = generate([build_messages(r, histories[r["trajectory_id"]]) for r in seeds],
                         sampling_seeds(len(seeds), turn, sampling_seed))
        for r, (text, cap_hit) in zip(seeds, texts):
            tid, target = r["trajectory_id"], rng["first"](r)
            row = score_row(task, r, text)
            ys[tid].append(row["normalized_output"])
            row.update({"task": task, "arm": arm, "turn": turn, "raw_generation": text, "cap_hit": cap_hit,
                        "command_raw_count": ask[tid], "command_norm": rng["norm"](ask[tid]), "feedback_text": None})
            if turn < spec["turns"]:
                if arm == "error":
                    nxt, row["feedback_text"] = target, BUILDERS[task]({**r, **row})
                else:
                    nxt = target
                    if arm != "fixed_target":
                        seen = [rng["norm"](target)] if arm == "calibrated" else ys[tid]
                        i, costs = select_command(model, lagged_state(seen, cfg["lag"]), grid,
                                                  rng["norm"](target), cfg["horizon"] if arm == "kompas" else 1)
                        nxt = raw[i]
                        row["next_command_cost"] = costs[i]
                    row["feedback_text"] = RANDOM_BUILDERS[task]({**r, **row}, ask[tid], nxt)
                ask[tid] = nxt
            histories[tid].append((text, row["feedback_text"] or ""))
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--seed", type=int, required=True, help="sampling seed, and the excitation seed fitted on")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(DEFAULT_ARMS))
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    outs = {a: OUT / f"core_closed_loop_{TASKS[args.task]['short']}_{a}_s{args.seed}" for a in args.arms}
    for o in outs.values():
        if o.exists():
            raise FileExistsError(f"{o} exists; outputs are never overwritten")
    seeds = [r for r in load_seed_rows(args.task) if r["topic_split"] == "test"]
    max_new = int(seeds[0]["decoding_config"]["max_new_tokens"])
    print(f"[{args.task}] {len(seeds)} test prompts x {TASK_SPEC[args.task]['turns']} turns x {args.arms}")
    path = excitation_path(args.task, args.seed)
    if args.dry_run:
        print(f"[dry-run] will fit on {path} (exists: {path.exists()})")
        return
    model = fit_on_excitation([json.loads(line) for line in path.open()], TASKS[args.task]["lag"])

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.agent_model, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=4096)

    def generate(prompts, request_seeds):
        params = [SamplingParams(**SAMPLE_DECODING, max_tokens=max_new, seed=s) for s in request_seeds]
        outputs = llm.chat(prompts, params, chat_template_kwargs={"enable_thinking": False})
        return [(o.outputs[0].text.strip(), len(o.outputs[0].token_ids) >= max_new) for o in outputs]

    for arm, out in outs.items():
        rows = run_arm(args.task, arm, seeds, model, args.seed, generate)
        out.mkdir(parents=True)
        with (out / "trajectories.jsonl").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r, default=float) + "\n")
        (out / "run_config.json").write_text(json.dumps({
            "task": args.task, "arm": arm, "agent_model": args.agent_model, "seed": args.seed,
            "decoding": {**SAMPLE_DECODING, "max_new_tokens": max_new}, "enable_thinking": False,
            "lag": TASKS[args.task]["lag"], "horizon": TASKS[args.task]["horizon"], "excitation": str(path),
            "command_model": model_to_dict(model), "provenance": provenance()}, indent=2) + "\n")
        print(f"[done] {arm}: {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
