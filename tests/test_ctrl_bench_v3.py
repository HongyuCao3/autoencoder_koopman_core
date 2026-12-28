"""Protocol v3 loop: stopping, delivery, cross-fitting, and every arm end to end on a fake generator."""
import json
import pathlib
import sys

import pytest

pytest.importorskip("ifbench")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/ctrl_bench"))
import common as C  # noqa: E402
import run_v3 as V  # noqa: E402

EXCITE = C.run_dir(C.OUT_ROOT, "qwen3_4b", "excite", 0) / "rows.jsonl"


@pytest.fixture(scope="module")
def setup():
    if not EXCITE.exists():
        pytest.skip("stored excite run not available")
    items = [it for it in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None) if it["split"] == "fit"]
    aimed, models, fold_of = V.prepare(items, 0, "qwen3_4b")
    return [it for it in aimed if it["column"] == "ifeval_WC"][:4], models, fold_of


def reply(n):
    return {"text": " ".join(["word"] * n), "tokens": n, "cap_hit": False}


@pytest.mark.parametrize("arm", V.ARMS)
def test_loop_stops_at_the_first_admissible_reading_and_delivers_it(setup, arm):
    items, models, fold_of = setup
    far = {it["item_id"]: (it["allowed"][0] - 5 if it["allowed"][0] > 6 else it["allowed"][1] + 50) for it in items}
    asked = []

    def generate(chats, seeds):
        asked.append(len(chats))
        good = [it["allowed"][0] if it["allowed"][0] > 0 else 1 for it in items]
        return [reply(g) if len(asked) == 2 else reply(far[it["item_id"]] + 1) for g, it in zip(good, items)]
    rows = V.closed_loop(items, arm, 0, generate, {k: reply(n) for k, n in far.items()}, models, fold_of)
    assert asked == [4, 4]
    assert all(r["delivered"] == (r["turn"] == 3) for r in rows)
    assert all(r["gap"] == 0 for r in rows if r["delivered"])


def test_without_a_hit_the_closest_reading_is_delivered(setup):
    items, models, fold_of = setup
    it = next(i for i in items if i["allowed"][0] > 60)
    lengths = iter([40, 55, 50, 55])
    rows = V.closed_loop([it], "fixed_target", 0, lambda c, s: [reply(next(lengths))], {it["item_id"]: reply(30)},
                         models, fold_of)
    assert [r["turn"] for r in rows if r["delivered"]] == [3]


def test_folds_never_share_a_prompt_and_cover_every_group(setup):
    items = [it for it in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None) if it["split"] == "fit"]
    fold_of = V.folds(items)
    groups = {V.group_of(it) for it in items}
    for f in range(V.FOLDS):
        assert {V.group_of(it) for it in items if fold_of[it["prompt_key"]] != f} == groups
    assert set(setup[1]) == set(range(V.FOLDS))


def test_copies_are_labelled_from_the_text():
    base = dict(item_id="a", column="c", unit="word", reference=100, prompt_key="p")
    rows = [{**base, "turn": t, "y": y, "command": c, "text": x}
            for t, y, c, x in [(1, 80, 100, "A"), (2, 90, 120, "B"), (3, 90, 110, "B"), (4, 100, 100, "C")]]
    got = V.switched_rows(json.loads(json.dumps(rows)))
    assert [(r["copied"], r["mode"], r["first"]) for r in got] == [(False, False, True), (True, False, False), (False, True, False)]
    assert (got[1]["y"], got[1]["y_prev"], got[1]["c"], got[1]["c_prev"]) == (0.9, 0.8, 1.1, 1.2)


def test_confirmation_refuses_prompts_the_models_were_fitted_on(setup):
    items = C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None)
    held = [it for it in items if it["split"] == "eval"]
    aimed, models, fold_of = V.prepare_confirm(held, 0, "qwen3_4b")
    assert len(aimed) == len(held) == 651 and set(models) == {0} and all("target" in it for it in aimed)
    with pytest.raises(ValueError, match="used to fit"):
        V.prepare_confirm(held + [next(it for it in items if it["split"] == "fit")], 0, "qwen3_4b")
    with pytest.raises(ValueError, match="own excite run"):
        V.prepare_confirm(held, 3, "qwen3_4b")


def test_the_new_collie_prompts_are_new():
    path = C.REPO / "datasets/ctrl_bench/v3_collie_new/items.jsonl"
    old = {it["prompt_key"] for it in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None)}
    new = [it["prompt_key"] for it in C.load_items(path, None, None)]
    assert len(new) == len(set(new)) and not old & set(new)
