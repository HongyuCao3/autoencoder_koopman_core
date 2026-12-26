"""E3a: the sentiment_t5 feedback rule, its random-command form, and the analysis `--task` path."""
import importlib.util
import json
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


arm = _load("run_core_collection_arm")
fb = _load("reconstruct_core_feedback")
ana = _load("core_excite_b_identifiability")
TASK = "sentiment_t5"


def test_landed_feedback_is_reproduced_byte_exactly():
    rows = [r for r in fb.load(TASK) if r["feedback_text"]]
    assert len(rows) == 240
    assert all(fb.fb_sentiment_t5(r) == r["feedback_text"] for r in rows)


@pytest.mark.parametrize("target,score", [(0.1, 0.9), (0.5, 0.1), (0.9, 0.1)])
def test_unwitnessed_direction_raises(target, score):
    with pytest.raises(NotImplementedError):
        fb.fb_sentiment_t5({"effective_norm": target, "normalized_output": score, "topic": "rain"})


def test_random_feedback_is_truthful_and_uses_only_landed_phrases():
    landed = {t: next(r for r in fb.load(TASK) if r["turn"] == 1 and r["effective_norm"] == t)
              for t in arm.SENTIMENT_LEVELS}
    for i, level in enumerate(arm.SENTIMENT_LEVELS):
        row = {"normalized_output": 0.4321, "topic": landed[level]["topic"]}
        text = arm.random_feedback_sentiment(row, asked=0, command=i)
        assert text.startswith(f"Your previous sentiment score was 0.432; the target is {level:.2f} (")
        request = text.split("). ", 1)[1].split(".", 1)[0]
        assert request in landed[level]["prompt_text"]
        assert text.endswith(fb.SENTIMENT_TAIL)


def test_schedule_covers_the_five_levels_and_ignores_the_target():
    seeds = arm.load_seed_rows(TASK)
    cmds = arm.draw_commands(len(seeds), 5, TASK, seed=0)
    assert len(cmds) == 60 and all(len(c) == 4 for c in cmds)
    assert set(np.concatenate(cmds)) == {0, 1, 2, 3, 4}
    target = np.array([r["effective_norm"] for r in seeds])
    assert np.corrcoef(target, [c[0] for c in cmds])[0, 1] ** 2 < 0.1


class _FakeLLM:
    def __init__(self, **_):
        pass

    def chat(self, prompts, sampling, **_):
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(
            text=m[-1]["content"], token_ids=[0])]) for m in prompts]


def _fake_score(text):
    """Reads the level the last request asked for, so the planted B is 1."""
    for level in arm.SENTIMENT_LEVELS:
        if f"target is {level:.2f}" in text:
            return level
    raise AssertionError(text)


def test_collection_then_analysis_recovers_a_planted_command_effect(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=_FakeLLM, SamplingParams=lambda **k: k))
    monkeypatch.setattr(arm, "sentiment_score", _fake_score)
    for seed in ana.SEEDS:
        monkeypatch.setattr(sys, "argv", [
            "x", "--task", TASK, "--agent-model", "stub", "--command-policy", "random", "--command-seed",
            str(seed), "--disable-thinking", "--out-dir", str(tmp_path / f"arm_{seed}")])
        arm.main()
    rows = [json.loads(l) for l in (tmp_path / "arm_0" / "trajectories.jsonl").open()]
    assert len(rows) == 300
    assert all(r["normalized_output"] == r["command_norm"] for r in rows)

    monkeypatch.setattr(ana, "N_RESAMPLES", 50)
    monkeypatch.setitem(ana.TASKS[TASK], "in_template", str(tmp_path / "arm_{seed}" / "trajectories.jsonl"))
    monkeypatch.setattr(sys, "argv", ["x", "--task", TASK, "--out-dir", str(tmp_path / "res")])
    ana.main()
    out = json.loads((tmp_path / "res" / "summary.json").read_text())
    assert (out["lag"], out["horizon"]) == (1, 3)
    assert out["verdict"]["gate_pass"]
    for s in out["per_seed"].values():
        assert abs(s["main_element_CB"]["point"] - 1.0) < 1e-3
        assert s["main_element_CB"]["n_transitions"] == 180
        assert s["identifiability"]["rank"] == 4


def test_branch_policy_is_refused_for_sentiment(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "--task", TASK, "--agent-model", "n", "--out-dir", "/x", "--dry-run",
                                      "--command-policy", "branch", "--command-seed", "0", "--disable-thinking"])
    with pytest.raises(SystemExit):
        arm.main()
    assert "sentence_length_t10 only" in capsys.readouterr().err


def test_sampling_seeds_depend_on_seed_trajectory_and_turn_only():
    a = arm.sampling_seeds(5, 2, 0)
    assert a == arm.sampling_seeds(9, 2, 0)[:5]
    assert len(set(a) | set(arm.sampling_seeds(5, 3, 0)) | set(arm.sampling_seeds(5, 2, 1))) == 15


def test_closed_loop_arms_share_everything_but_the_ask():
    import run_core_closed_loop as loop
    from koopman_ae.core import AugmentedKoopmanModel
    task = "sentence_length_t10"
    seeds = [r for r in arm.load_seed_rows(task) if r["topic_split"] == "test" and r["target_raw_count"] > 20][:4]
    model = AugmentedKoopmanModel()
    model.A, model.B, model.c = np.zeros((4, 4)), np.array([[1.0], [0], [0], [0]]), np.zeros(4)
    model.A[0, 0], model.B[0, 0] = 0.5, 0.5

    def generate(prompts, request_seeds):
        return [("word " * 12, False) for _ in prompts]
    rows = {a: loop.run_arm(task, a, seeds, model, 0, generate) for a in loop.ARMS}
    for a in loop.ARMS:
        assert len(rows[a]) == 40
        assert all(r["command_raw_count"] == r["target_raw_count"] for r in rows[a] if r["turn"] == 1)
    assert all(r["command_raw_count"] == r["target_raw_count"] for r in rows["fixed_target"] + rows["error"])
    later = [r for r in rows["greedy_h1"] if r["turn"] == 2]
    assert later and all(r["command_raw_count"] > r["target_raw_count"] for r in later)
    held = {}
    for r in rows["calibrated"]:  # one command per prompt, whatever the replies were
        if r["turn"] > 1:
            held.setdefault(r["trajectory_id"], set()).add(r["command_raw_count"])
    assert held and all(c == {r["target_raw_count"]} for r in seeds for c in [held[r["trajectory_id"]]])
    model.c = np.array([-0.1, 0, 0, 0])  # replies fall short of the ask: the schedule asks for 0.2 more
    for r in loop.run_arm(task, "calibrated", seeds, model, 0, generate):
        if r["turn"] > 1:
            assert r["command_raw_count"] == min(r["target_raw_count"] + 19, 100)
    for r in rows["error"]:
        if r["turn"] < 10:
            assert r["feedback_text"] == arm.BUILDERS[task](r)
