import pathlib
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/ctrl_bench"))
pytest.importorskip("ifbench")
import analyze_wording as Z  # noqa: E402
import common as C  # noqa: E402
import run_wording as R  # noqa: E402
from koopman_ae.switched_koopman import SwitchedKoopman  # noqa: E402

ITEM = {"item_id": "a", "prompt_key": "k", "column": "ifeval_WC", "unit": "word", "reference": 100, "target": 100,
        "allowed": [95, 105], "kwargs": {}, "messages": [{"role": "user", "content": "Write."}]}


def turn(k, c, y, text):
    return {"item_id": "a", "turn": k, "command": c, "y": y, "text": text}


def model():
    return SwitchedKoopman(np.zeros(2), 1.0, -0.2, np.array([-.01, 0., .01]), np.zeros(6), 0.0)


@pytest.mark.parametrize("unit,kw", [("word", {}), ("character", {}), ("paragraph", {}), ("keyword", {"keyword": "tea "})])
def test_every_message_carries_the_same_numbers_and_no_hint(unit, kw):
    it = {**ITEM, "unit": unit, "kwargs": kw}
    for n, w in R.CONDITIONS:
        m = R.message(it, 1, 12, w)
        assert re.findall(r"\d+", m) == (["12", "1"] if w == "W3" else ["1", "12"])
        assert ("unchanged" in m) == (w == "nocopy") and not re.search(r"\bnew\b|repeat|different", m)
    assert R.message(it, 1, 12, "W0") == C.feedback(it, 1, 12)
    assert R.message(it, 1, 12, "nocopy").replace(R.NOCOPY, "") == C.feedback(it, 1, 12)


def test_build_branches_missed_conversations_only():
    old = [turn(1, 100, 60, "one"), turn(2, 100, 80, "two"), turn(3, 100, 80, "two")]
    jobs = R.build([ITEM], old, {"ifeval_WC/word": model()})
    assert len(jobs) == 9 and [(j["number"], j["wording"]) for j in jobs] == R.CONDITIONS
    assert {j["c"] for j in jobs if j["number"] == "same"} == {100}
    assert {j["c"] for j in jobs if j["number"] == "other"} == {120}      # delivers c - 20
    assert [m["content"] for m in jobs[0]["chat"]][:-1] == ["Write.", "one", C.feedback(ITEM, 60, 100), "two"]
    assert R.build([ITEM], [old[0], turn(2, 100, 99, "two")], {}) == []
    assert R.build([{**ITEM, "column": "collie_Para"}], old, {}) == []
    with pytest.raises(ValueError):
        R.build([ITEM], [old[0], turn(2, 90, 80, "two"), old[2]], {"ifeval_WC/word": model()})


def test_other_number_is_never_the_last_request_or_the_reading():
    past = [turn(1, 100, 60, "one"), turn(2, 100, 120, "two")]
    assert R.other_number(ITEM, model(), past) not in (100, 120)


def rows(p):
    """p: copy chance per condition; in range when not copied and the number changed."""
    rng, out = np.random.default_rng(0), []
    for s in range(3):
        for i in range(200):
            u = rng.random()
            for n, w in R.CONDITIONS:
                c = u < p.get((n, w), p[n])
                out.append({"seed": s, "item_id": str(i), "prompt_key": str(i), "number": n, "wording": w, "copied": bool(c),
                            "copied_loose": bool(c), "kept": None if i == 0 else float(c), "in_range": not c and n == "other",
                            "passed": False, "cap_hit": False, "previous_was_copy": i % 2 == 0, "stored_copied": u < p["same"]})
    return out


def test_readings():
    number = Z.analyse(rows({"same": .7, "other": .2}))
    assert number["holds"] == {k: True for k in ("W-1", "W-2", "W-3", "W-4")}
    assert number["numbers"]["drop from the wording"]["value"] == 0
    sentence = Z.analyse(rows({"same": .2, ("same", "W0"): .7, "other": .2}) )
    assert sentence["self_check_ok"] is False and sentence["holds"] is None  # stored rate .2 against .7
    both = rows({"same": .7, "other": .2, ("same", "W1"): .35, ("same", "W2"): .35, ("same", "W3"): .35})
    r = Z.analyse(both)
    assert r["holds"]["W-1"] is False and r["holds"]["W-2"] is True
    with pytest.raises(ValueError):
        Z.analyse(both[1:])
    with pytest.raises(ValueError):
        Z.analyse(both + both[:1])
