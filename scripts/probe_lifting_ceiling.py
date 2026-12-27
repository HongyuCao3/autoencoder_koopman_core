#!/usr/bin/env python3
"""Is there anything for an autoencoder Koopman model to learn? A ceiling probe.

Exploratory, CPU only, reads existing random-command trajectories. One-step prediction of
the next reading y' from the state at turn t and the command, on prompt-disjoint folds:
  linear          ridge on [y_t, y_(t-1), c, turn]            (the paper's model)
  nonlinear       boosted trees / RBF kernel on the same      (ceiling for any lifting of the readings)
  text            ridge on readings + 16 PCs of the reply's embedding (Qwen3-Embedding-0.6B)
  text_nonlinear  boosted trees on the same                   (ceiling for a learned lifting of the text)
Score: share of the linear model's squared error removed; bootstrap over prompts.
RULE, written before the run: an AE line has room on a kind of state if the share is
significantly positive in at least half of the data sets. One-step error is a diagnostic
here, never a headline. Readings are y / r clipped to [0, 5], for looping replies.

  embed    (vLLM env) one shard of reply embeddings -> npz
  analyze  (dkvar env) the table
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "persona_drift_control/outputs"
MODELS = ("nonlinear_trees", "nonlinear_rbf", "text", "text_nonlinear")


def load() -> list[dict]:
    """One record per trajectory: data set, prompt group, y, c, texts."""
    out = []
    for tag in ("qwen3_4b", "qwen3_8b"):
        for s in range(3):
            by: dict = {}
            for r in map(json.loads, (OUTPUTS / f"ctrl_bench_{tag}_excite_s{s}/rows.jsonl").open()):
                by.setdefault(r["item_id"], []).append(r)
            for t in by.values():
                t.sort(key=lambda r: r["turn"])
                k = max(t[0]["reference"], 1)
                out.append({"data": f"{tag}/{t[0]['column']}/{t[0]['unit']}", "group": t[0]["prompt_key"],
                            "y": [min(r["y"] / k, 5.0) for r in t], "c": [r["command"] / k for r in t],
                            "text": [r["text"] for r in t]})
    for task in ("sentence_length", "sentiment"):
        for s in range(3):
            by = {}
            for r in map(json.loads, (OUTPUTS / f"core_excite_sampled_{task}_{s}/trajectories.jsonl").open()):
                by.setdefault(r["trajectory_id"], []).append(r)
            for t in by.values():
                t.sort(key=lambda r: r["turn"])
                out.append({"data": f"core/{task}", "group": t[0]["topic"], "y": [r["normalized_output"] for r in t],
                            "c": [r["command_norm"] for r in t], "text": [r["raw_generation"] for r in t]})
    return out


def embed(shard: int, shards: int, out: pathlib.Path) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer
    done = set()  # a rerun only fills gaps
    for f in out.glob("*.npz"):
        done |= set(np.load(f, allow_pickle=True)["texts"])
    # ties in length broken by the text itself: set order differs between processes
    texts = sorted({x for t in load() for x in t["text"][:-1]} - done, key=lambda x: (len(x), x))[shard::shards]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    model = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", dtype=torch.float32).eval()
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            enc = tok([x or " " for x in texts[i:i + 16]], padding=True, truncation=True, max_length=384,
                      return_tensors="pt")
            vecs.append(torch.nn.functional.normalize(model(**enc).last_hidden_state[:, -1], dim=-1).numpy())
            if i % 320 == 0:
                print(i, len(texts), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"shard{shard}_{len(done)}.npz", texts=np.array(texts, dtype=object), vecs=np.concatenate(vecs))


def analyze(store: pathlib.Path, out: pathlib.Path) -> None:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if out.exists():
        raise FileExistsError(out)
    vec = {}
    for f in sorted(store.glob("shard*.npz")):
        z = np.load(f, allow_pickle=True)
        vec.update(zip(z["texts"], z["vecs"]))
    data: dict = {}
    for t in load():
        for k in range(len(t["y"]) - 1):
            data.setdefault(t["data"], []).append(
                (t["group"], [t["y"][k], t["y"][max(k - 1, 0)], t["c"][k + 1], k + 1], vec[t["text"][k]], t["y"][k + 1]))
    alphas = np.logspace(-4, 4, 17)

    def ridge():
        return make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))

    def trees():
        return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=15,
                                             l2_regularization=1.0, random_state=0)

    def rbf():
        return GridSearchCV(make_pipeline(StandardScaler(), KernelRidge(kernel="rbf")),
                            {"kernelridge__alpha": [0.01, 0.1, 1.0], "kernelridge__gamma": [0.02, 0.1, 0.5]}, cv=3)
    report = {}
    for name, rows in sorted(data.items()):
        g = np.array([r[0] for r in rows])
        X, E, y = (np.array([r[i] for r in rows], float) for i in (1, 2, 3))
        n_groups = len(set(g))
        se = {m: np.zeros(len(y)) for m in ("linear", *MODELS)}
        for tr, te in GroupKFold(min(5, n_groups)).split(X, y, g):
            pca = PCA(min(16, len(tr) - 1), random_state=0).fit(E[tr])
            XE = np.column_stack([X, pca.transform(E)])
            mean, sd = y[tr].mean(), y[tr].std() + 1e-9
            for m, f, Z in (("linear", ridge, X), ("nonlinear_trees", trees, X), ("nonlinear_rbf", rbf, X),
                            ("text", ridge, XE), ("text_nonlinear", trees, XE)):
                pred = f().fit(Z[tr], (y[tr] - mean) / sd).predict(Z[te]) * sd + mean
                se[m][te] = (pred - y[te]) ** 2
        ids, gi = np.unique(g, return_inverse=True)
        w = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=2000)
        base = np.bincount(gi, se["linear"])
        res = {"n_prompts": len(ids), "n_rows": len(y), "rmse_linear": float(np.sqrt(se["linear"].mean())),
               "r2_linear": float(1 - se["linear"].mean() / y.var())}
        for m in MODELS:
            b = 1 - (w @ np.bincount(gi, se[m])) / np.maximum(w @ base, 1e-15)
            res[m] = {"share_removed": float(1 - se[m].sum() / se["linear"].sum()),
                      "ci95": np.percentile(b, [2.5, 97.5]).tolist()}
        report[name] = res
        print(f"{name:36s} n={len(ids):3d} rmse {res['rmse_linear']:.3f} " + "  ".join(
            f"{m} {res[m]['share_removed']:+.2f} [{res[m]['ci95'][0]:+.2f},{res[m]['ci95'][1]:+.2f}]" for m in MODELS), flush=True)
    summary = {m: {"positive": sum(r[m]["ci95"][0] > 0 for r in report.values()),
                   "negative": sum(r[m]["ci95"][1] < 0 for r in report.values()), "of": len(report)} for m in MODELS}
    print(json.dumps(summary, indent=1))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "data_sets": report}, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("embed", "analyze"))
    ap.add_argument("--store", type=pathlib.Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out", type=pathlib.Path, default=REPO / "results/lifting_ceiling/summary.json")
    a = ap.parse_args()
    embed(a.shard, a.shards, a.store) if a.step == "embed" else analyze(a.store, a.out)
