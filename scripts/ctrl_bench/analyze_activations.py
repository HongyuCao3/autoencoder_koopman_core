#!/usr/bin/env python3
"""A1 gate: does the state before the reply tell more about copying than the controller's own features?

Both probes are ridge logistic regressions fitted on `excite` (fit prompts, three seeds pooled):
    external    the v3 copy features plus turn, reading, request, signed gap, previous reply length, and the group
    + states    the same, plus the leading principal components of one layer
Layer, number of components and ridge are chosen by 5-fold cross-validation over FIT prompts only. The gate reads the
log-loss difference on `random` (eval prompts), bootstrapped over prompts. Control: the same pipeline with states
shuffled between rows of the same group, turn and request status. It keeps what those visible labels say, so it may
help a little; the true states must beat it as well as the external features.
Secondary, no gate: the next reading of rewritten replies, on the log scale.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from koopman_ae.switched_koopman import copy_features, fit_logistic, sigmoid  # noqa: E402

SIZES, RIDGES, FOLDS = (16, 64), (1.0, 10.0, 100.0, 1000.0), 5


def external(meta: list[dict], groups: list[str]) -> np.ndarray:
    v = {k: np.array([float(m[k]) for m in meta]) for k in ("y", "c", "c_prev", "scale", "turn", "n_tokens_prev", "mode")}
    y, c, c_prev = (np.clip(v[k] / v["scale"], 0, 5) for k in ("y", "c", "c_prev"))
    base = np.stack([copy_features(c[i], c_prev[i], y[i], bool(v["mode"][i]), v["turn"][i] == 2) for i in range(len(meta))])
    more = np.stack([v["turn"] == 4, v["turn"] == 5, y, c, np.clip(c - y, -2, 2), np.log1p(v["n_tokens_prev"])], 1)
    return np.hstack([base, more, [[float(m["group"] == g) for g in groups] for m in meta]])


def standardise(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mu, sd = train.mean(0), train.std(0)
    sd[sd < 1e-9] = 1.0
    return [(x - mu) / sd for x in (train, *others)]


def with_one(x: np.ndarray) -> np.ndarray:
    return np.hstack([x, np.ones((len(x), 1))])


def fit_predict(X, t, X_new, ridge: float, kind: str) -> np.ndarray:
    X, X_new = standardise(X, X_new)
    if kind == "copy":
        return np.clip(sigmoid(with_one(X_new) @ fit_logistic(with_one(X), t, ridge)), 1e-6, 1 - 1e-6)
    mu = t.mean()
    return mu + X_new @ np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ (t - mu))


def loss(pred, t, kind: str) -> np.ndarray:
    return -(t * np.log(pred) + (1 - t) * np.log(1 - pred)) if kind == "copy" else (pred - t) ** 2


def components(H: np.ndarray, fit: np.ndarray, k: int) -> np.ndarray:
    """Scores on the top-k principal directions of the standardised fit rows (no labels), scaled to unit variance."""
    Z, A = standardise(H[fit].astype(np.float64), H.astype(np.float64))
    w, U = np.linalg.eigh(Z @ Z.T) if len(Z) < Z.shape[1] else np.linalg.eigh(Z.T @ Z)
    keep = np.argsort(w)[::-1][:k]
    V = Z.T @ U[:, keep] / np.sqrt(np.maximum(w[keep], 1e-9)) if len(Z) < Z.shape[1] else U[:, keep]
    S = A @ V
    sd = S[fit].std(0)
    return S / np.where(sd < 1e-6 * max(sd.max(), 1e-12), np.inf, sd)


def cv_loss(X, t, fold, ridge, kind) -> float:
    return float(np.concatenate([loss(fit_predict(X[fold != f], t[fold != f], X[fold == f], ridge, kind), t[fold == f], kind)
                                 for f in range(FOLDS)]).mean())


def auc(score, t) -> float:
    pos, neg = score[t == 1], np.sort(score[t == 0])
    if not len(pos) or not len(neg):
        return float("nan")
    return float((np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).mean() / (2 * len(neg)))


def boot(d: np.ndarray, keys: np.ndarray, n: int = 2000) -> list[float]:
    u, g = np.unique(keys, return_inverse=True)
    s, m = np.bincount(g, d), np.bincount(g)
    w = np.random.default_rng(0).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n)
    return np.percentile((w @ s) / (w @ m), [2.5, 97.5]).tolist()


def shuffled(meta: list[dict]) -> np.ndarray:
    rng, cells, out = np.random.default_rng(0), {}, np.arange(len(meta))
    for i, m in enumerate(meta):
        cells.setdefault((m["arm"], m["group"], m["turn"], m["c"] == m["c_prev"]), []).append(i)
    for idx in cells.values():
        out[idx] = rng.permutation(idx)
    return out


def analyse(meta: list[dict], layer, layers: list[int], kind: str = "copy") -> dict:
    """`layer(l)` returns the (rows, d) states of layer l."""
    fit = np.array([m["arm"] == "excite" for m in meta])
    shared = {m["prompt_key"] for m in meta if m["arm"] == "excite"} & {m["prompt_key"] for m in meta if m["arm"] != "excite"}
    if shared:
        raise ValueError(f"{len(shared)} prompts are in both fit and eval")
    use = np.array([kind == "copy" or not m["copied"] for m in meta])
    t = (np.array([float(m["copied"]) for m in meta]) if kind == "copy" else
         np.array([np.log((m["y_next"] + 1) / (m["scale"] + 1)) for m in meta]))
    keys, seeds = np.array([m["prompt_key"] for m in meta]), np.array([m["seed"] for m in meta])
    E = external(meta, sorted({m["group"] for m in meta}))
    a, b = fit & use, ~fit & use
    names = np.random.default_rng(0).permutation(np.unique(keys[a]))
    fold = np.array([{k: i % FOLDS for i, k in enumerate(names)}[k] for k in keys[a]])
    r0 = min(RIDGES, key=lambda r: cv_loss(E[a], t[a], fold, r, kind))
    base = fit_predict(E[a], t[a], E[b], r0, kind)
    l0, perm = loss(base, t[b], kind), shuffled(meta)
    out = {"kind": kind, "n_fit": int(a.sum()), "n_eval": int(b.sum()), "n_eval_prompts": len(set(keys[b])),
           "external": {"ridge": r0, "loss": float(l0.mean())}}
    if kind == "copy":
        out["external"]["auc"] = auc(base, t[b])
    losses = {}
    for name in ("states", "shuffled"):
        table = {}
        best = (np.inf, None, None, None, None)
        for l in layers:
            H = layer(l)
            S = components(H if name == "states" else H[perm], a, max(SIZES))
            for k in SIZES:
                X = np.hstack([E, S[:, :k]])
                for r in RIDGES:
                    v = cv_loss(X[a], t[a], fold, r, kind)
                    table[f"{l}/{k}/{r:g}"] = v
                    if v < best[0]:
                        best = (v, l, k, r, X)
        _, l, k, r, X = best
        pred = fit_predict(X[a], t[a], X[b], r, kind)
        losses[name] = loss(pred, t[b], kind)
        d = losses[name] - l0
        res = out[name] = {"layer": l, "components": k, "ridge": r, "loss": float(l0.mean() + d.mean()),
                           "difference": float(d.mean()), "ci95": boot(d, keys[b]),
                           "per_seed": [float(d[seeds[b] == s].mean()) for s in sorted(set(seeds))], "cv": table}
        if kind == "copy":
            res["auc"] = auc(pred, t[b])
            m = [x for x, keep in zip(meta, b) if keep]
            strata = {"request changed": np.array([x["c"] != x["c_prev"] and x["c"] != x["y"] for x in m]),
                      "request repeated": np.array([x["turn"] > 2 and x["c"] == x["c_prev"] and x["c"] != x["y"] for x in m])}
            res["strata"] = {q: {"n": int(z.sum()), "copied": float(t[b][z].mean()), "auc_external": auc(base[z], t[b][z]),
                                 "auc": auc(pred[z], t[b][z]), "difference": float(d[z].mean()), "ci95": boot(d[z], keys[b][z])}
                             for q, z in strata.items() if z.any()}
    d = losses["states"] - losses["shuffled"]
    out["states - shuffled"] = {"difference": float(d.mean()), "ci95": boot(d, keys[b])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=pathlib.Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if len(set(args.seeds)) < 3:
        ap.error("three different seeds are the least that can be reported")
    dirs = [args.root / f"activations_{args.tag}_s{s}" for s in args.seeds]
    config = [json.loads((d / "run_config.json").read_text()) for d in dirs]
    if any(c["max_per_arm"] is not None for c in config):
        raise ValueError("a timing trial is not data")
    meta = [json.loads(x) for d in dirs for x in (d / "meta.jsonl").open()]
    H = [np.load(d / "states.npy", mmap_mode="r") for d in dirs]
    report = {"tag": args.tag, "seeds": args.seeds, "sources": [c["provenance"]["git_sha"] for c in config],
              "first_token_in_top_k": [c["first_token_in_top_k"] for c in config]}
    for kind in ("copy", "reading"):
        report[kind] = analyse(meta, lambda l: np.concatenate([h[l] for h in H]), list(range(H[0].shape[0])), kind)
        r = report[kind]
        print(args.tag, kind, "external", {k: round(v, 4) for k, v in r["external"].items()})
        for n in ("states", "shuffled"):
            v = r[n]
            print(f"  + {n:8s} layer {v['layer']} k {v['components']} ridge {v['ridge']:g}: {v['difference']:+.4f} "
                  f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] per seed {np.round(v['per_seed'], 4)} auc {v.get('auc', float('nan')):.3f}")
            for q, z in v.get("strata", {}).items():
                print(f"      {q}: n {z['n']} auc {z['auc_external']:.3f} -> {z['auc']:.3f}, {z['difference']:+.4f} {np.round(z['ci95'], 4)}")
    c = report["copy"]
    report["gate_passed"] = c["states"]["ci95"][1] < 0 and c["states - shuffled"]["ci95"][1] < 0
    print("states - shuffled", c["states - shuffled"])
    print("A1 for this model:", "PASSED" if report["gate_passed"] else "NOT PASSED")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
