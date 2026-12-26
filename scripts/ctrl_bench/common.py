"""Pieces shared by the ctrl_bench runners (protocol v2): items, prompts, commands, provenance."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import subprocess

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
EXTERNAL = pathlib.Path("/home/hcao2/external")
OUT_ROOT = REPO / "persona_drift_control/outputs"
PROTOCOL = "v2.1"
TURNS = 5
LAG = 1
HORIZON = 3
ALPHA = 1e-6
MAX_NEW_TOKENS = 2048
MAX_MARGIN = 0.4  # of r; the half-width of the candidate grid
MAX_MODEL_LEN = 24576  # longest prompt (9,939 tokens) + five capped replies + four instructions
DECODING = {"sample": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
            "greedy": {"temperature": 0.0, "top_p": 1.0, "top_k": -1}}
PLURAL = {"word": "words", "unique word": "unique words", "sentence": "sentences",
          "paragraph": "paragraphs separated by ***", "character": "characters, counting spaces"}


def load_items(path: pathlib.Path, columns: list[str] | None, max_items: int | None) -> list[dict]:
    items = [json.loads(line) for line in path.open()]
    known = {it["column"] for it in items}
    if columns:
        if set(columns) - known:
            raise ValueError(f"unknown columns {sorted(set(columns) - known)}; have {sorted(known)}")
        items = [it for it in items if it["column"] in columns]
    if max_items and len(items) > max_items:
        fit = [it for it in items if it["split"] == "fit"]
        n_fit = round(max_items * len(fit) / len(items))
        items = fit[:n_fit] + [it for it in items if it["split"] == "eval"][: max_items - n_fit]
    return items


def with_target(item: dict, residual_sd: float) -> dict:
    """The number the black-box arms steer to (protocol v2).

    A one-sided limit ("at least N") is met by exactly N with no slack, so its
    target sits one residual sd of the fitted model inside the limit: at least
    one unit, at most 40% of r. Exact values and two-sided ranges keep r.
    """
    lo, hi = item["allowed"]
    r = item["reference"]
    margin = max(1, math.ceil(min(residual_sd, MAX_MARGIN) * r - 1e-9))
    if hi is None:
        target = r + margin
    elif r == hi and lo < hi:
        target = max(r - margin, 0 if item["unit"] == "keyword" else 1, lo)
    else:
        target = r
    return {**item, "target": target}


def aim(item: dict) -> int:
    """`target` once with_target has set it; the excitation arm still centres on r."""
    return item.get("target", item["reference"])


def candidates(item: dict) -> list[int]:
    """Nine integers spread over the aim +/- 40%; for a small aim, where those collapse, +/- 2."""
    r = aim(item)
    grid = {int(round(c)) for c in np.linspace(0.6 * r, 1.4 * r, 9)} | {r}
    if len(grid) < 5:
        grid |= {r + d for d in range(-2, 3)}
    floor = 0 if item["unit"] == "keyword" else 1
    return sorted({c for c in grid if c >= floor} | {r})


def scale(item: dict) -> int:
    return max(item["reference"], 1)


def feedback(item: dict, y: int, command: int) -> str:
    """The one instruction every black-box arm sends; arms differ in `command` only."""
    tail = " Keep following every other requirement of the original request. Output only the response."
    if item["unit"] == "keyword":
        word = item["kwargs"]["keyword"].strip()
        return (f'Your previous response used the word "{word}" {y} time{"" if y == 1 else "s"}. Rewrite it so that '
                f'the word "{word}" appears exactly {command} time{"" if command == 1 else "s"}.' + tail)

    def count(n: int) -> str:
        return f"{n} {item['unit'] if n == 1 else PLURAL[item['unit']]}"
    return f"Your previous response had {count(y)}. Rewrite it so that it has exactly {count(command)}." + tail


def request_seed(seed: int, *parts) -> int:
    """Per-request sampling seed; it leaves the arm out, so arms share their random numbers."""
    return int(hashlib.sha256(json.dumps([seed, *parts]).encode()).hexdigest()[:8], 16)


def run_dir(root: pathlib.Path, tag: str, arm: str, seed: int) -> pathlib.Path:
    return root / f"ctrl_bench_{tag}_{arm}_s{seed}"


def provenance() -> dict:
    def git(path, *a):
        return subprocess.run(["git", "-C", str(path), *a], check=True, capture_output=True, text=True).stdout.strip()
    dirty = git(REPO, "status", "--porcelain")
    return {"git_sha": git(REPO, "rev-parse", "HEAD"), "git_dirty": bool(dirty), "protocol": PROTOCOL,
            "external_sha": {n: git(EXTERNAL / n, "rev-parse", "HEAD") for n in ("IFBench", "Collie", "TMPC")}}


def write_run(out: pathlib.Path, rows: list[dict], config: dict) -> None:
    out.mkdir(parents=True)
    with (out / "rows.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    cap = sum(r["cap_hit"] for r in rows) / len(rows)
    print(f"[done] {out.name}: {len(rows)} rows, cap hit {cap:.4f}", flush=True)
