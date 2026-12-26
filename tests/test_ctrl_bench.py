"""ctrl_bench protocol v2: checkers, prompts, the arm loop and RE-Control, without a GPU."""
import json
import pathlib
import random
import sys

import numpy as np
import pytest

pytest.importorskip("ifbench")
pytest.importorskip("collie")
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/ctrl_bench"))

import common as C  # noqa: E402
import re_control as rc  # noqa: E402
import run as runner  # noqa: E402
from checkers import measure, passed, reward  # noqa: E402

ITEMS = [json.loads(line) for line in (REPO / "datasets/ctrl_bench/v1/items.jsonl").open()]
PURE = {it["constraint_id"]: it for it in ITEMS if it["benchmark"] != "collie"}


def text_with(n, sep=" "):
    return sep.join(f"w{i}" for i in range(n))


def fake_llm(conversations, seeds, max_tokens=C.MAX_NEW_TOKENS):
    """Writes about as many words as the last number it was asked for."""
    out = []
    for chat, seed in zip(conversations, seeds):
        asked = [int(w) for w in chat[-1]["content"].replace(".", " ").split() if w.isdigit()]
        n = max(1, (asked[-1] if asked else 50) + random.Random(seed).randint(-9, 9))
        out.append({"text": text_with(n), "tokens": n, "cap_hit": False})
    return out


def test_split_is_by_prompt_and_every_group_has_both_sides():
    side = {}
    for it in ITEMS:
        assert side.setdefault(it["messages"][0]["content"], it["split"]) == it["split"]
    groups = {(it["column"], it["unit"]) for it in ITEMS}
    assert {(it["column"], it["unit"], it["split"]) for it in ITEMS} == {(*g, s) for g in groups for s in ("fit", "eval")}


@pytest.mark.parametrize("cid", sorted(PURE))
def test_measured_count_decides_the_official_verdict(cid):
    it = PURE[cid]
    lo, hi = it["allowed"]
    seps = {"length_constraints:number_sentences": ". ", "length_constraints:number_paragraphs": "\n***\n"}
    for n in {max(lo - 1, 1), max(lo, 1), lo + 1, hi or lo + 5, (hi or lo) + 1}:
        text = text_with(n, seps.get(cid, " "))
        if cid == "keywords:frequency":
            text = " ".join([it["kwargs"]["keyword"]] * n)
        y = measure(it, text)
        assert y == n
        assert passed(it, text) == (lo <= y and (hi is None or y <= hi))
        assert (reward(it, text) == 1.0) == passed(it, text)


def test_paragraph_prompts_use_the_divider_the_checker_accepts():
    for it in ITEMS:
        if it["column"] == "ifbench_NP":
            assert "* * *" not in it["messages"][-1]["content"] and "***" in it["messages"][-1]["content"]


def test_candidates_contain_the_reference_and_stay_legal():
    for it in ITEMS:
        c = C.candidates(it)
        assert it["reference"] in c and len(c) >= 3 and c == sorted(set(c)) and len(c) <= 10
        assert c[0] >= (0 if it["unit"] == "keyword" else 1) or it["reference"] == c[0]


def test_target_sits_inside_one_sided_limits_and_nowhere_else_moves():
    for it in ITEMS:
        lo, hi = it["allowed"]
        for sd in (0.01, 0.2, 5.0):
            t = C.with_target(it, sd)["target"]
            assert lo <= t and (hi is None or t <= hi)
            if hi is None:
                assert it["reference"] + 1 <= t <= max(it["reference"] + 1, np.ceil(1.4 * it["reference"]))
            elif it["reference"] != hi or lo == hi:
                assert t == it["reference"]
    at_least = next(it for it in ITEMS if it["column"] == "ifeval_WC" and it["allowed"] == [300, None])
    less = next(it for it in ITEMS if it["column"] == "ifeval_WC" and it["allowed"][1] == 100)
    assert C.with_target(at_least, 0.2)["target"] == 360 and C.with_target(less, 0.2)["target"] == 80
    assert 360 in C.candidates(C.with_target(at_least, 0.2)) and 300 in C.candidates(at_least)


def test_arms_send_the_same_instruction_up_to_the_number():
    it = PURE["length_constraints:number_words"]
    a, b = C.feedback(it, 7, 100), C.feedback(it, 7, 250)
    assert a.replace("100", "250") == b
    assert "1 word." in C.feedback(it, 1, 1) and "words" not in C.feedback(it, 1, 1)


def test_arm_loop_end_to_end(tmp_path):
    items = [it for it in ITEMS if it["column"] == "ifeval_WC"]
    arms = ["base", "excite", *runner.BLACK_BOX]
    runner.run(arms, items, 0, fake_llm, tmp_path, "m", {})
    rows = {a: [json.loads(line) for line in (C.run_dir(tmp_path, "m", a, 0) / "rows.jsonl").open()] for a in arms}
    n_eval = sum(it["split"] == "eval" for it in items)
    assert len(rows["base"]) == n_eval
    first = {r["item_id"]: r["text"] for r in rows["base"]}
    for a in runner.BLACK_BOX:
        assert len(rows[a]) == n_eval * C.TURNS
        assert all(r["text"] == first[r["item_id"]] for r in rows[a] if r["turn"] == 1)
    assert not {r["item_id"] for r in rows["excite"]} & set(first)
    assert all(r["command"] == r["target"] for r in rows["fixed_target"] if r["turn"] > 1)
    assert any(r["target"] != r["reference"] for r in rows["fixed_target"])
    held = {}
    for r in rows["calibrated"]:
        if r["turn"] > 1:
            held.setdefault(r["item_id"], set()).add(r["command"])
    assert len(held) == n_eval and all(len(c) == 1 for c in held.values())
    targets = [{r["item_id"]: r["target"] for r in rows[a]} for a in runner.BLACK_BOX]
    assert all(t == targets[0] for t in targets)
    assert all(r["target"] == r["reference"] for r in rows["excite"])
    models = json.loads((C.run_dir(tmp_path, "m", "excite", 0) / "command_models.json").read_text())
    assert models["ifeval_WC/word"]["B"][0][0] == pytest.approx(1.0, abs=0.3)
    by_id = {it["item_id"]: it for it in runner.aimed(items, models)}
    ys = {}
    for r in rows["kompas"]:  # offline replay of the logged decisions
        hist = ys.setdefault(r["item_id"], [])
        if r["turn"] > 1:
            command, extra = runner.choose(by_id[r["item_id"]], "kompas", 0, r["turn"], hist, models)
            assert command == r["command"] and np.allclose(extra["costs"], r["costs"])
        hist.append(r["y"])
    with pytest.raises(FileExistsError):
        runner.run(["base"], items, 0, fake_llm, tmp_path, "m", {})


# --- RE-Control -----------------------------------------------------------

def tiny_model():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, eos_token_id=1, pad_token_id=0, bos_token_id=None)
    return Qwen3ForCausalLM(cfg).eval()


class TinyTokenizer:
    eos_token_id, pad_token_id = 1, 0

    def apply_chat_template(self, chat, **kwargs):
        assert kwargs["enable_thinking"] is False
        return chat[-1]["content"]

    def __call__(self, prompts, **kwargs):
        import torch
        from transformers import BatchEncoding
        ids = [[int(t) for t in p.split()] for p in prompts]
        width = max(map(len, ids))
        return BatchEncoding({"input_ids": torch.tensor([[0] * (width - len(i)) + i for i in ids]),
                              "attention_mask": torch.tensor([[0] * (width - len(i)) + [1] * len(i) for i in ids])})

    def decode(self, seq, skip_special_tokens):
        return " ".join(str(int(t)) for t in seq if int(t) > 1)


def test_unsteered_generation_matches_transformers():
    import torch
    model, tok = tiny_model(), TinyTokenizer()
    prompts = ["5 6 7 8 9", "11 12"]
    ours = rc.generate(model, tok, [[{"role": "user", "content": p}] for p in prompts], C.DECODING["greedy"], None,
                       max_new_tokens=12, keep_states=True)
    for p, r in zip(prompts, ours):
        ids = torch.tensor([[int(t) for t in p.split()]])
        ref = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=12)[0, ids.shape[1]:]
        assert r["text"] == tok.decode(ref, True)
        assert r["states"].shape == (r["tokens"], 32)


def test_batches_respect_the_token_budget_and_keep_the_order():
    items = [{"messages": [{"role": "user", "content": str(n)}]} for n in (10, 9939, 50, 8320, *range(100, 140))]
    seen = []

    def fn(chats):
        ns = [int(c[0]["content"]) for c in chats]
        seen.append(ns)
        return [{"n": n} for n in ns]
    out = rc.in_batches(items, 32, fn, lambda m: int(m[0]["content"]))
    assert [r["n"] for r in out] == [int(it["messages"][0]["content"]) for it in items]
    assert all(len(b) <= 32 and len(b) * (max(b) + C.MAX_NEW_TOKENS) <= rc.BATCH_TOKENS for b in seen)
    assert len(seen[0]) == 12 and max(map(len, seen)) == 32


def test_value_training_and_ascent_raise_the_value():
    import torch
    torch.manual_seed(0)
    good = torch.randn(32)
    replies = [{"states": torch.randn(6, 32) * 0.3 + (good if i % 2 else -good)} for i in range(24)]
    value, losses = rc.train_value(replies, [1.0 if i % 2 else -1.0 for i in range(24)], "cpu", 0, epochs=600, hidden=64)
    assert losses[-1] < 0.3 * losses[0]
    h = torch.zeros(3, 32)
    moved = rc.ascend(value, h, 0.1, 30)
    assert (value(moved) > value(h)).all() and h.abs().sum() == 0
    assert torch.equal(rc.ascend(value, h, 0.1, 0), h)


def test_top_p_top_k_sampling_keeps_only_the_nucleus():
    import torch
    logits = torch.log(torch.tensor([[0.5, 0.35, 0.1, 0.05]])).repeat(400, 1)
    drawn = rc.pick(logits, {"temperature": 1.0, "top_p": 0.8, "top_k": 3}, torch.Generator().manual_seed(0))
    assert set(drawn.tolist()) == {0, 1}


def test_pilot_check_accepts_a_clean_run_and_catches_a_changed_command(tmp_path, monkeypatch, capsys):
    import pilot_check
    path = REPO / "datasets/ctrl_bench/v1/items.jsonl"
    items = C.load_items(path, ["ifeval_WC"], 50)
    n = {s: sum(it["split"] == s for it in items) for s in ("fit", "eval")}
    arms = ["base", "excite", "calibrated", "greedy_h1", "kompas"]
    runner.run(arms, items, 0, fake_llm, tmp_path, "p",
               {"items": str(path), "n_items": n, "provenance": {"protocol": C.PROTOCOL, "git_sha": "x"}})
    monkeypatch.setattr(sys, "argv", ["x", "--tag", "p", "--seed", "0", "--out-root", str(tmp_path), "--arms", *arms])
    assert pilot_check.main() == 0
    rows = C.run_dir(tmp_path, "p", "kompas", 0) / "rows.jsonl"
    lines = [json.loads(line) for line in rows.open()]
    lines[-1]["command"] += 1
    rows.write_text("".join(json.dumps(r) + "\n" for r in lines))
    assert pilot_check.main() == 1
    assert "1 logged commands differ from the offline choice" in capsys.readouterr().out
