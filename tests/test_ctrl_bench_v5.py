"""Protocol v5: the prompt set, identical treatment of the arms, and the channel choice."""
import json
import pathlib
import re
import sys

import numpy as np
import pytest

pytest.importorskip("ifbench")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/ctrl_bench"))
import common as C  # noqa: E402
import run_v5 as V  # noqa: E402

CLOSED = V.ARMS[1:]


@pytest.fixture(scope="module")
def items():
    return C.load_items(V.ITEMS, None, None)


def fitted(items, gain):
    fit = [it for it in items if it["split"] == "fit"]
    g = V.fake_generator(0, gain)
    return V.fit(V.closed_loop(fit, "excite", 0, g, V.first_replies(fit, 0, g), None))


@pytest.fixture(scope="module")
def model(items):
    return fitted(items, (0.25, 0.6))


def test_eval_prompts_are_the_ones_v4_never_ran(items):
    v4 = {json.loads(x)["prompt_key"]: json.loads(x)["split"] for x in (C.REPO / "datasets/ctrl_bench/v4_pairs/items.jsonl").open()}
    assert {s: sum(it["split"] == s for it in items) for s in ("fit", "dev", "eval")} == {"fit": 100, "dev": 200, "eval": 450}
    assert all((it["split"] == "eval") == (v4[it["prompt_key"]] == "eval") for it in items)
    assert len({it["prompt_key"] for it in items}) == 750 and all(100 <= it["reference"] <= 500 for it in items)


def test_the_fit_finds_the_stronger_channel_and_the_controller_uses_it(items):
    dev = [it for it in items if it["split"] == "dev"]
    for gain, share in (((0.2, 0.7), (0.9, 1.0)), ((0.7, 0.2), (0.0, 0.1))):
        m = fitted(items, gain)
        assert (m["theta"][5, 0] > m["theta"][4, 0]) == (gain[1] > gain[0])
        past = [{"y": [110, 200]}]
        hard = [C.with_target(it, 0.1) for it in dev if it["reference"] > 180]
        words = np.mean([V.choose(it, "channel", 0, 2, past, m)[0] for it in hard])
        assert share[0] <= words <= share[1]


def test_arms_differ_only_in_what_they_ask_for(items, model):
    held = [C.with_target(it, 0.1) for it in items if it["split"] == "dev"][:12]
    logs = {}
    for arm in CLOSED:
        log = logs[arm] = []

        def generate(chats, seeds):
            log.append(([re.sub(r"exactly \d+ (unique words|words in total)", "exactly C", c[-1]["content"]) for c in chats], list(seeds)))
            return [{"text": "same few words", "tokens": 3, "cap_hit": False} for _ in chats]
        rows = V.closed_loop(held, arm, 0, generate, {it["item_id"]: {"text": "a b c d", "tokens": 4, "cap_hit": False} for it in held}, model)
        assert len(rows) == 60 and sum(r["delivered"] for r in rows) == 12
    assert all(log == logs["fixed_target"] for log in logs.values())


@pytest.mark.parametrize("arm", CLOSED)
def test_loop_stops_at_the_first_pass_and_delivers_it(items, model, arm):
    it = C.with_target(next(i for i in items if i["split"] == "dev"), 0.1)
    texts = iter(["x y z", " ".join(f"w{k}" for k in range(it["reference"]))])
    rows = V.closed_loop([it], arm, 0, lambda c, s: [{"text": next(texts), "tokens": 1, "cap_hit": False}],
                         {it["item_id"]: {"text": "x", "tokens": 1, "cap_hit": False}}, model)
    assert [r["turn"] for r in rows if r["delivered"]] == [3] == [r["turn"] for r in rows if r["passed"]]


def test_candidate_sets(items, model):
    it, past = C.with_target(next(i for i in items if i["reference"] > 300), 0.1), [{"y": [100, 200]}]
    assert V.choose(it, "narrow", 0, 2, past, model)[1] in C.candidates(it)
    assert V.choose(it, "wide", 0, 2, past, model)[0] == 0 and V.choose(it, "longer", 0, 2, past, model) == (1, 300)
    assert V.choose({**it, "target": 250}, "ratio", 0, 2, past, model) == (1, 500)
    assert V.choose({**it, "target": 600}, "ratio", 0, 2, past, model) == (1, 800)
    assert (min(V.multiples(100)), max(V.multiples(100))) == (70, 400)


def test_one_channel_only_is_refused(items):
    rows = [{"item_id": str(i), "turn": t, "y": [50 + i + t, 90 + 2 * i + t], "text": f"{i}{t}", "channel": 0, "command": 80 + i}
            for i in range(30) for t in (1, 2, 3)]
    with pytest.raises(ValueError, match="both channels"):
        V.fit(rows)
