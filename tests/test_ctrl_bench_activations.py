import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/ctrl_bench"))
import analyze_activations as A  # noqa: E402
import common as C  # noqa: E402
import extract_activations as X  # noqa: E402
from run import closed_loop  # noqa: E402


def test_rebuilt_chats_are_the_ones_the_replies_came_from():
    every = C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None)
    items = [next(it for it in every if it["column"] == c and it["split"] == "fit")
             for c in ("ifbench_WC", "ifeval_KF", "collie_Sent", "collie_Para")]
    sent, n = [], [0]

    def generate(chats, seeds):
        sent.extend([list(c) for c in chats])
        n[0] += 1
        return [{"text": "same words here." if n[0] == 3 else f"word {n[0]} " * n[0], "tokens": 3, "cap_hit": False} for _ in chats]
    first = {it["item_id"]: {"text": "same words here.", "tokens": 3, "cap_hit": False} for it in items}
    rows = closed_loop(items, "excite", 0, generate, first, None)
    got = X.transitions(rows, {it["item_id"]: it for it in items})
    want = [c for c in sent if c[0] != items[-1]["messages"][0]]
    assert len(got) == 12 and sorted(map(str, (t["chat"] for t in got))) == sorted(map(str, want))
    replies = {(r["item_id"], r["turn"]): r for r in rows}
    for t in got:
        m = t["meta"]
        assert t["reply"] == replies[m["item_id"], m["turn"]]["text"] and m["y"] == replies[m["item_id"], m["turn"] - 1]["y"]
        assert m["copied"] == (replies[m["item_id"], m["turn"] - 1]["text"] == t["reply"])


def test_hooks_read_the_residual_stream_at_the_last_token():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                         num_attention_heads=2, num_key_value_heads=1, head_dim=8)).eval()
    ids = [3, 7, 9, 11, 2]
    H, logits = X.last_token_states(model, ids)
    with torch.no_grad():
        ref = model(input_ids=torch.tensor([ids]), output_hidden_states=True)
    assert H.shape == (3, 16)
    for l in range(2):  # the library applies the final norm to the last entry
        np.testing.assert_allclose(H[l], ref.hidden_states[l + 1][0, -1].numpy(), atol=1e-6)
    np.testing.assert_allclose(model.model.norm(torch.tensor(H[2])).detach().numpy(), ref.hidden_states[3][0, -1].numpy(), atol=1e-6)
    np.testing.assert_allclose(logits, ref.logits[0, -1].numpy(), atol=1e-6)


def fake(signal: float, seed: int):
    rng, meta = np.random.default_rng(seed), []
    for arm, n in (("excite", 80), ("random", 120)):
        for i in range(n):
            for s in range(3):
                mood, c_prev, mode = rng.normal(), 100, False
                for turn in range(2, 6):
                    c, y = int(rng.choice([80, 100, 120])), int(rng.integers(60, 140))
                    z = signal * mood - 1 + 2 * (c == c_prev)
                    copied = bool(rng.random() < 1 / (1 + np.exp(-z)))
                    meta.append({"item_id": f"{arm}{i}", "prompt_key": f"{arm}{i}", "group": "g", "arm": arm, "seed": s,
                                 "turn": turn, "scale": 100, "y": y, "y_prev": y, "c": c, "c_prev": c_prev, "mode": mode,
                                 "n_tokens_prev": 100, "copied": copied, "y_next": y if copied else c, "mood": mood})
                    c_prev, mode = c, copied
    H = rng.normal(size=(len(meta), 30))
    H[:, 0] = 5 * np.array([m["mood"] for m in meta])
    return meta, H


def test_probe_finds_a_hidden_switch_and_the_shuffled_control_does_not():
    meta, H = fake(2.0, 0)
    noise = np.random.default_rng(1).normal(size=H.shape)
    r = A.analyse(meta, lambda l: H if l == 1 else noise, [0, 1])
    assert r["states"]["layer"] == 1 and r["states"]["ci95"][1] < 0 and r["states"]["auc"] > r["external"]["auc"]
    assert r["shuffled"]["ci95"][1] >= 0 and r["states - shuffled"]["ci95"][1] < 0


def test_probe_reports_nothing_when_states_carry_nothing_new():
    meta, H = fake(0.0, 2)
    r = A.analyse(meta, lambda l: H, [0])
    assert r["states"]["ci95"][1] >= 0


def test_a_prompt_in_both_splits_is_refused():
    meta, H = fake(1.0, 3)
    meta[-1]["prompt_key"] = "excite0"
    with pytest.raises(ValueError, match="both fit and eval"):
        A.analyse(meta, lambda l: H, [0])


def test_components_do_not_depend_on_the_eval_rows_and_auc_handles_ties():
    H = np.random.default_rng(0).normal(size=(50, 80))
    fit = np.arange(50) < 30
    other = H.copy()
    other[~fit] += 7
    np.testing.assert_allclose(np.abs(A.components(H, fit, 5)[fit]), np.abs(A.components(other, fit, 5)[fit]), atol=1e-8)
    assert A.auc(np.array([1., 1., 1., 1.]), np.array([0, 1, 0, 1])) == 0.5
