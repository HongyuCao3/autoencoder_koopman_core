#!/usr/bin/env python3
"""Can the repository's AE-Koopman collect the nonlinearity seen on random-command data?

Exploratory follow-up to docs/experiments/lifting_ceiling_results.md: on sentence_length
(6,804 rows) trees and kernels removed ~16% of the linear model's one-step error. Here the
real thing: multi-step rollouts (H = 6 / 3, commands as sent), folds split by topic.
  linear        AugmentedKoopmanModel
  linear_curve  the same with a piecewise-linear command (hinges at .25/.5/.75): still
                linear in the state, no autoencoder
  ae_two_stage  DeepAugmentedKoopmanAutoencoder, reconstruction_then_ridge, k = 16 (paper)
  ae_joint      the same trained jointly with the one-step loss
RULE, written before the run: AE has room on this data if an AE beats `linear` with an
interval above 0. It earns a main line only if it also beats `linear_curve`.
"""
from __future__ import annotations

import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from koopman_ae.command_mpc import lagged_state  # noqa: E402

TASKS = {"sentence_length": (3, 6), "sentiment": (1, 3)}  # lag, horizon: those of E3b
SEEDS, FOLDS = (0, 1, 2), 6
OUT = REPO / "results/ae_on_excitation/summary.json"
MODELS = ("linear_curve", "ae_two_stage", "ae_joint")


def load(task: str) -> list[dict]:
    out = []
    for s in range(3):
        by: dict = {}
        path = REPO / f"persona_drift_control/outputs/core_excite_sampled_{task}_{s}/trajectories.jsonl"
        for r in map(json.loads, path.open()):
            by.setdefault(r["trajectory_id"], []).append(r)
        for t in by.values():
            t.sort(key=lambda r: r["turn"])
            out.append({"topic": t[0]["topic"], "y": [r["normalized_output"] for r in t],
                        "c": [r["command_norm"] for r in t]})
    return out


def transitions(trajs, lag):
    rows = [(lagged_state(t["y"][:k], lag), t["c"][k], lagged_state(t["y"][:k + 1], lag))
            for t in trajs for k in range(1, len(t["y"]))]
    Z, c, Zn = (np.array([r[i] for r in rows], float) for i in range(3))
    return Z, c, Zn


def command(c, curve: bool) -> np.ndarray:
    c = np.asarray(c, float).reshape(-1)
    return np.column_stack([c, *(np.maximum(c - k, 0) for k in (0.25, 0.5, 0.75))]) if curve else c[:, None]


def job(args):
    task, name, fold, seed = args
    import torch
    torch.set_num_threads(1)
    from koopman_ae.core import (AugmentedKoopmanModel, DeepAugmentedKoopmanAutoencoder,
                                 DeepAugmentedKoopmanConfig)
    lag, H = TASKS[task]
    trajs = load(task)
    topics = np.random.default_rng(0).permutation(sorted({t["topic"] for t in trajs}))
    parts = np.array_split(topics, FOLDS)
    test_topics, val_topics = set(parts[fold]), set(parts[(fold + 1) % FOLDS])
    test = [t for t in trajs if t["topic"] in test_topics]
    rest = [t for t in trajs if t["topic"] not in test_topics]
    if name.startswith("ae"):
        Z, c, Zn = transitions([t for t in rest if t["topic"] not in val_topics], lag)
        Zv, cv, Znv = transitions([t for t in rest if t["topic"] in val_topics], lag)
        model = DeepAugmentedKoopmanAutoencoder(state_dim=lag + 1, target_dim=1, output_dim=1, name=name,
                                                config=DeepAugmentedKoopmanConfig(
            latent_dim=16, num_epochs=300, random_state=seed, device="cpu", early_stopping_patience=30,
            training_mode="joint" if name == "ae_joint" else "reconstruction_then_ridge"))
        model.fit(Z, c[:, None], Zn, Z_val=Zv, R_val=cv[:, None], Z_next_val=Znv)
    else:
        Z, c, Zn = transitions(rest, lag)
        model = AugmentedKoopmanModel(output_dim=1, alpha=1e-6).fit(Z, command(c, name == "linear_curve"), Zn)
    rows = []  # (topic, squared error); every start with a full lag window and H steps left
    for start in range(lag + 1, len(test[0]["y"]) - H + 1):
        z = np.array([lagged_state(t["y"][:start], lag) for t in test])
        for h in range(H):
            z = np.asarray(model.predict_next_z(z, command([t["c"][start + h] for t in test], name == "linear_curve")))
            rows += [(t["topic"], float((z[i, 0] - t["y"][start + h]) ** 2)) for i, t in enumerate(test)]
    return task, name, fold, seed, rows


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    jobs = [(t, m, f, s) for t in TASKS for m in ("linear", *MODELS) for f in range(FOLDS)
            for s in (SEEDS if m.startswith("ae") else (0,))]
    got: dict = {}
    with ProcessPoolExecutor(16) as pool:
        for task, name, fold, seed, rows in pool.map(job, jobs):
            got.setdefault((task, name), {}).setdefault(seed, []).extend(rows)
    report = {}
    for task in TASKS:
        topics = np.array([r[0] for r in got[task, "linear"][0]])
        se = {}
        for m in ("linear", *MODELS):
            assert all([r[0] for r in v] == topics.tolist() for v in got[task, m].values())
            se[m] = np.mean([[r[1] for r in v] for v in got[task, m].values()], 0)
        ids, g = np.unique(topics, return_inverse=True)
        w = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=2000)
        tot = {m: np.bincount(g, se[m]) for m in se}
        res = {"n_topics": len(ids), "n_rows": len(topics), "mse": {m: float(v.mean()) for m, v in se.items()}, "share_removed": {}}
        for m, ref in [(m, "linear") for m in MODELS] + [("ae_two_stage", "linear_curve"), ("ae_joint", "linear_curve")]:
            res["share_removed"][f"{m} vs {ref}"] = {"point": float(1 - tot[m].sum() / tot[ref].sum()),
                "ci95": np.percentile(1 - (w @ tot[m]) / (w @ tot[ref]), [2.5, 97.5]).tolist()}
        report[task] = res
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
