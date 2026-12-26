#!/usr/bin/env python3
"""Acceptance check for the ctrl_bench pilot (ctrl_bench_rerun_plan.md section 4).

Row counts, cap hits, one protocol version, and an offline replay of every
black-box target and command from the logged readings. Reads outputs only.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
import common as C  # noqa: E402
import run as runner  # noqa: E402

MAX_CAP_SHARE = 0.05


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", nargs="+", default=[*runner.ARMS, "re_control"])
    ap.add_argument("--out-root", type=pathlib.Path, default=C.OUT_ROOT)
    args = ap.parse_args()
    failures = []
    for arm in args.arms:
        d = C.run_dir(args.out_root, args.tag, arm, args.seed)
        cfg = json.loads((d / "run_config.json").read_text())
        rows = [json.loads(line) for line in (d / "rows.jsonl").open()]
        looped = arm == "excite" or arm in runner.BLACK_BOX
        want = cfg["n_items"]["fit" if arm == "excite" else "eval"] * (C.TURNS if looped else 1)
        cap = float(np.mean([r["cap_hit"] for r in rows]))
        bad = []
        if len(rows) != want:
            bad.append(f"{len(rows)} rows, expected {want}")
        if cap > MAX_CAP_SHARE:
            bad.append(f"cap hit share {cap:.3f}")
        if cfg["provenance"]["protocol"] != C.PROTOCOL or not cfg["provenance"]["git_sha"]:
            bad.append("provenance")
        if arm in runner.BLACK_BOX:
            models = json.loads(pathlib.Path(cfg["command_models"]).read_text())
            seen = {r["item_id"] for r in rows}
            items = {it["item_id"]: it for it in runner.aimed(
                [it for it in C.load_items(pathlib.Path(cfg["items"]), None, None) if it["item_id"] in seen], models)}
            off = sum(items[r["item_id"]]["target"] != r["target"] for r in rows)
            if off:
                bad.append(f"{off} logged targets differ from the offline ones")
            ys: dict[str, list[int]] = {}
            wrong = 0
            for r in sorted(rows, key=lambda r: r["turn"]):
                hist = ys.setdefault(r["item_id"], [])
                if r["turn"] > 1:
                    wrong += runner.choose(items[r["item_id"]], arm, args.seed, r["turn"], hist, models)[0] != r["command"]
                hist.append(r["y"])
            if wrong:
                bad.append(f"{wrong} logged commands differ from the offline choice")
        last = [r for r in rows if r["turn"] == max(x["turn"] for x in rows)]
        print(f"{arm:13s} rows {len(rows):4d}  cap {cap:.3f}  final-turn pass "
              f"{np.mean([r['passed'] for r in last]):.3f}  {'FAIL: ' + '; '.join(bad) if bad else 'ok'}")
        failures += bad
    print("PILOT ACCEPTED" if not failures else "PILOT REJECTED")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
