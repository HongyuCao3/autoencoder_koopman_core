#!/usr/bin/env python3
"""Protocol v4, section 4: how many first-turn prompts of the multi-turn files are still unused. Read-only, zero GPU."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
from ifbench import instructions_util as U

import common as C


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def main() -> None:
    items = [json.loads(x) for f in ("v1", "v3_collie_new") for x in (C.REPO / f"datasets/ctrl_bench/{f}/items.jsonl").open()]
    seen, fresh, n_all = {norm(it["messages"][0]["content"]) for it in items}, [], 0
    for name in ("ifbench", "ifeval"):
        for r in pd.read_parquet(C.EXTERNAL / f"ctrl_bench_raw/{name}_constraints.parquet").itertuples():
            n_all += 1
            q, a = r.messages[0]["content"], r.messages[1]["content"]
            if norm(q) not in seen:
                seen.add(norm(q))
                fresh.append((hashlib.sha256(q.encode()).hexdigest()[:12], U.count_words(a), U.count_sentences(a), "```" in a))
    w, s, code = (np.array([f[k] for f in fresh]) for k in (1, 2, 3))
    size = (w >= 80) & (w <= 600) & (s >= 4) & (s <= 30)
    ratio = w / np.maximum(s, 1)
    print(f"rows {n_all}, unused prompts {len(fresh)}, reply 80-600 words and 4-30 sentences {size.sum()}, "
          f"also 8-30 words per sentence {(size & (ratio >= 8) & (ratio <= 30)).sum()}, "
          f"also no code block {(size & (ratio >= 8) & (ratio <= 30) & ~code).sum()}")


if __name__ == "__main__":
    main()
