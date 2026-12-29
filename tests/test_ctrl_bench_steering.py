import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/ctrl_bench"))
import analyze_steering as Z  # noqa: E402
import common as C  # noqa: E402
import steer_activations as S  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                        initializer_range=0.5)).eval()


def slow(model, ids, add, every, u, layer, eos):
    """No cache, no padding, no batch: the reference."""
    import torch
    seq, out, n = list(ids), [], len(ids)
    for x in u:
        def hook(_m, _i, o):
            h = (o[0] if isinstance(o, tuple) else o).clone()
            h[:, n - 1:(None if every else n)] += torch.tensor(add, dtype=h.dtype)
            return (h, *o[1:]) if isinstance(o, tuple) else h
        k = model.model.layers[layer].register_forward_hook(hook)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([seq])).logits[:, -1]
        k.remove()
        t = int(S.pick_tokens(logits, torch.tensor([x], dtype=torch.float32))[0])
        out.append(t)
        seq.append(t)
        if t in eos:
            break
    return out


def test_batched_steered_sampling_equals_the_plain_loop(tiny):
    rng = np.random.default_rng(0)
    ids = [rng.integers(3, 40, n).tolist() for n in (4, 9, 6, 13, 6, 5)]
    add = rng.normal(size=(6, 16)) * np.array([0, 3, 3, 0, 5, 5])[:, None]
    every, U, eos = [False, False, True, False, True, False], rng.random((6, 25)), {1, 2, 7}
    got = S.generate(tiny, ids, add, every, U, 1, eos, 0)
    want = [slow(tiny, *a, 1, eos) for a in zip(ids, add, every, U)]
    assert got == want
    assert len({len(g) for g in got}) > 2  # rows left the batch at different steps
    plain = S.generate(tiny, ids, 0 * add, every, U, 1, eos, 0)
    assert plain != got and plain[0] == got[0]
    assert not tiny.model.layers[1]._forward_hooks


def test_sampling_follows_temperature_top_k_and_top_p():
    torch = pytest.importorskip("torch")
    logits = torch.log(torch.tensor([.5, .25, .15, .1])) * C.DECODING["sample"]["temperature"]
    u = torch.linspace(0.0005, 0.9995, 1000)
    f = np.bincount(S.pick_tokens(logits.repeat(1000, 1), u).numpy(), minlength=4) / 1000
    np.testing.assert_allclose(f, [.5 / .9, .25 / .9, .15 / .9, 0], atol=2e-3)


def test_requests_and_directions():
    assert S.requests_for(100, 120, "word") == {"repeat": 120, "lower": 70, "higher": 130}
    assert S.requests_for(2, 5, "sentence") == {"repeat": 5, "lower": 1, "higher": 3}
    assert S.requests_for(1, 5, "sentence") is None and S.requests_for(1, 5, "keyword") is not None
    assert S.requests_for(100, 100, "word") is None and S.requests_for(100, 70, "word") is None
    rng = np.random.default_rng(0)
    meta = [{"group": "ab"[i % 2], "turn": 3, "c": 1, "c_prev": 1, "copied": bool(rng.random() < (.2, .8)[i % 2])} for i in range(4000)]
    H = rng.normal(size=(4000, 6))
    H[:, 0] += [2.0 * m["copied"] for m in meta]
    H[:, 1] += [9.0 * (m["group"] == "b") for m in meta]  # differs between subtasks only: must not enter
    d = S.copy_direction(H, meta)
    np.testing.assert_allclose(d, [2, 0, 0, 0, 0, 0], atol=0.15)
    r = S.random_direction(d, 0, "x")
    assert np.isclose(np.linalg.norm(r), np.linalg.norm(d)) and not np.allclose(r, S.random_direction(d, 0, "y"))


def test_strength_choice_skips_strengths_that_break_replies():
    rows = []
    def add(n, s, rate, bad):
        rows.extend({"condition": n, "position": "last", "strength": s, "copied": i < rate * 100, "cap_hit": i >= 100 - bad * 100,
                     "repetitive": False, "text": "x"} for i in range(100))
    add("none", 0.0, .4, .02)
    for s, gap, bad in ((1.0, .1, .02), (2.0, .2, .03), (4.0, .3, .06), (8.0, .4, .5)):
        add("copy+", s, .4 + gap / 2, .02)
        add("copy-", s, .4 - gap / 2, bad)
    best, tab = S.choose(rows, "last")
    assert best["strength"] == 4.0 and len(tab) == 4 and not tab[3]["allowed"]


def fake(shift_p, factor_b, n=1500):
    rng, rows = np.random.default_rng(0), []
    for i in range(n):
        level = rng.normal(0, .1)
        for cond in Z.NAMES:
            sign = {"copy+": 1, "copy-": -1}.get(cond, 0)
            for req, c in (("repeat", 120), ("lower", 70), ("higher", 130)):
                copied = bool(rng.random() < .4 + sign * shift_p)
                b = .75 * (factor_b if cond == "copy+" else 1)
                y = 100 if copied else 100 * (1 + level + b * (c / 100 - 1) + rng.normal(0, .1))
                rows.append({"seed": i % 3, "item_id": str(i), "prompt_key": str(i), "condition": cond, "request": req, "y": 100,
                             "c": c, "y_next": y, "copied": copied, "cap_hit": False, "repetitive": False, "text": "x"})
    return rows


def test_gate_tells_a_separable_switch_from_one_that_also_moves_B(monkeypatch):
    monkeypatch.setattr(Z, "N_BOOT", 200)
    r = Z.analyse(fake(.2, 1.0))
    assert r["gate"] == {"p moves more than random": True, "B within 20%": True, "B shown to leave 20%": False}
    assert abs(r["numbers"]["B none"]["value"] - .75) < .03
    assert abs(r["numbers"]["response minus (1-p)B copy+"]["value"]) < .04
    r = Z.analyse(fake(.2, .5))
    assert not r["gate"]["B within 20%"] and r["gate"]["B shown to leave 20%"]
    assert not Z.analyse(fake(0, 1.0))["gate"]["p moves more than random"]
