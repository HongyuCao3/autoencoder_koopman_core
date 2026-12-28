"""Protocol v4: the prompt set, and that every arm is run and judged the same way."""
import json
import pathlib
import re
import sys
import types

import numpy as np
import pytest

pytest.importorskip("ifbench")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/ctrl_bench"))
import common as C  # noqa: E402
import run as R  # noqa: E402
import run_v4 as V  # noqa: E402
from count_fresh_prompts import norm  # noqa: E402


@pytest.fixture(scope="module")
def items():
    return C.load_items(V.ITEMS, None, None)


@pytest.fixture(scope="module")
def fitted(items):
    fit = [it for it in items if it["split"] == "fit"]
    generate = V.fake_generator(0)
    models = V.fit_all(V.closed_loop(fit, "excite", 0, generate, V.first_replies(fit, 0, generate), None))
    return V.aim_all([it for it in items if it["split"] == "dev"][::15], models), models


def test_prompts_are_unused_unique_and_split_once(items):
    old = {norm(json.loads(x)["messages"][0]["content"]) for f in ("v1", "v3_collie_new")
           for x in (C.REPO / f"datasets/ctrl_bench/{f}/items.jsonl").open()}
    new = [norm(it["messages"][0]["content"]) for it in items]
    assert len(new) == len(set(new)) == 750 and not old & set(new)
    assert all(p["constraint_id"] in V.passed.__globals__["INSTRUCTION_DICT"] for it in items for p in it["parts"])


def test_admissible_readings_are_exactly_what_the_checkers_accept(items):
    generate = V.fake_generator(3)
    for it, g in zip(items[::5], generate(items[::5], None)):
        text = g["text"]
        ys = V.read(it, text)
        assert [V.gap(p, y) == 0 for p, y in zip(it["parts"], ys)] == [V.passed(p, text) for p in it["parts"]]
        assert (V.score(it, ys) == 1) == all(V.passed(p, text) for p in it["parts"])


def test_arms_differ_only_in_the_numbers_they_ask_for(fitted):
    held, models = fitted
    seen = {}
    for arm in V.CLOSED:
        log = []

        def generate(chats, seeds):
            log.append(([re.sub(r"exactly \d+", "exactly N", c[-1]["content"]) for c in chats], list(seeds), [len(c) for c in chats]))
            return [{"text": "one word. " * 5, "tokens": 10, "cap_hit": False} for _ in chats]
        first = {it["item_id"]: {"text": "start here. " * 6, "tokens": 12, "cap_hit": False} for it in held}
        rows = V.closed_loop(held, arm, 0, generate, first, models)
        seen[arm] = log
        assert len(rows) == 5 * len(held) and sum(r["delivered"] for r in rows) == len(held)
    assert all(log == seen["fixed_target"] for log in seen.values())


@pytest.mark.parametrize("arm", V.CLOSED)
def test_loop_stops_when_both_readings_are_admissible(fitted, arm):
    held, models = fitted
    it = next(i for i in held if i["column"] == "pairs_WU")
    lo = it["parts"][0]["allowed"][0]
    good = " ".join(f"w{k}" for k in range(lo))
    asked = []

    def generate(chats, seeds):
        asked.append(1)
        return [{"text": good if len(asked) == 2 else "bad " * 9, "tokens": 1, "cap_hit": False}]
    rows = V.closed_loop([it], arm, 0, generate, {it["item_id"]: {"text": "x", "tokens": 1, "cap_hit": False}}, models)
    assert len(asked) == 2 and [r["turn"] for r in rows if r["delivered"]] == [3] and rows[-1]["passed"]


def test_tmpc5_is_rewarded_by_the_same_score(fitted, monkeypatch):
    held, _ = fitted
    texts = ["a b c.", "word " * 300, "x"]

    class Fake:
        def __init__(self, **cfg):
            assert cfg["schedule"] == [2, 1, 1, 1]

        def run(self, examples, policy, reward):
            return [{"generations": [{"text": t, "tokens": 3, "score": reward.score([e["messages"]], [t])[0]} for t in texts],
                     "aux_tokens": {"a": 1}, "guidelines": []} for e in examples]
    for name, attrs in {"tmpc": {}, "tmpc.methods": {}, "tmpc.methods.tmpc": {"TMPC": Fake},
                        "tmpc.registry": {"config": lambda *a: {"type": "tmpc"}}}.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    rows = R.tmpc_arm(held, "tmpc5", 0, None, reward_fn=lambda it, t: V.score(it, V.read(it, t)), row_fn=V.make_row)
    for it, r in zip(held, rows):
        assert r["score"] == max(V.score(it, V.read(it, t)) for t in texts)


def test_models_are_never_fitted_on_controlled_prompts(items, tmp_path):
    it = items[0]
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"prompt_key": it["prompt_key"]}) + "\n")
    with pytest.raises(ValueError, match="used to fit"):
        V.load_excite(path, [it])


def test_excitation_varies_both_commands_independently(items):
    fit = [it for it in items if it["split"] == "fit"]
    c = np.array([np.array(V.choose(it, "excite", 0, t, [], None)[0]) / [C.scale(p) for p in it["parts"]] for it in fit for t in (2, 3, 4)])
    assert abs(np.corrcoef(c.T)[0, 1]) < 0.15 and c.std(0).min() > 0.15
