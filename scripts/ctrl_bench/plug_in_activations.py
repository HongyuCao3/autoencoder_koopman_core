#!/usr/bin/env python3
"""A2 of koopman_theory_activation_plan.md: put the copy probability read from the states back into the operator.

One step on `random` (eval prompts), after a miss, where a copy cannot hit: P(hit) = (1 - p) q(request).
q is always the v3 rewrite branch (fitted on excite, same seed); only p changes:
    v3         the controller's own logistic model
    external   the A1 probe on visible features
    states     the A1 probe on visible features + the layer A1 chose on fit prompts
    none       p = 0
Second part, on rewritten replies only: does the response to the request (B) or to the last reading (a) drift with p?
The theory needs B and a to stay put while p moves. Observational; the intervention is A3.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

import analyze_activations as A
import common as C
from koopman_ae.switched_koopman import fit_huber
from run_v3 import gap, prepare_confirm


def within(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    _, k = np.unique(g, return_inverse=True)
    return x - (np.bincount(k, x) / np.bincount(k))[k]


def slopes(y, c, y1, g) -> np.ndarray:
    """(a, B) of y1 = a y + B c + group constant, Huber."""
    X = np.column_stack([within(y, g), within(c, g), np.ones(len(y))])
    return fit_huber(X, within(y1, g))[0][:2]


def boot_rows(keys: np.ndarray, n: int, rng):
    u, k = np.unique(keys, return_inverse=True)
    rows = [np.flatnonzero(k == j) for j in range(len(u))]
    for _ in range(n):
        yield np.concatenate([rows[j] for j in rng.integers(len(u), size=len(u))])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=pathlib.Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--a1", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    a1 = json.loads(args.a1.read_text())
    pick, r0 = a1["copy"]["states"], a1["copy"]["external"]["ridge"]
    dirs = [args.root / f"activations_{args.tag}_s{s}" for s in a1["seeds"]]
    meta = [json.loads(x) for d in dirs for x in (d / "meta.jsonl").open()]
    H = np.concatenate([np.load(d / "states.npy", mmap_mode="r")[pick["layer"]] for d in dirs])
    fit = np.array([m["arm"] == "excite" for m in meta])
    t = np.array([float(m["copied"]) for m in meta])
    E = A.external(meta, sorted({m["group"] for m in meta}))
    X = np.hstack([E, A.components(H, fit, max(A.SIZES))[:, :pick["components"]]])
    ev = np.flatnonzero(~fit)
    p = {"external": A.fit_predict(E[fit], t[fit], E[ev], r0, "copy"),
         "states": A.fit_predict(X[fit], t[fit], X[ev], pick["ridge"], "copy"), "none": np.zeros(len(ev))}
    check = float(A.loss(p["states"], t[ev], "copy").mean())
    assert abs(check - pick["loss"]) < 1e-6, "this is not the probe A1 reported"

    base = [i for i in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None) if i["split"] == "eval"]
    models, items = {}, {}
    for s in a1["seeds"]:
        aimed, m, _ = prepare_confirm(base, s, args.tag)
        models[s], items = m[0]["switched"], {i["item_id"]: i for i in aimed}
    miss, hit, q, v3 = [], [], [], []
    for j in ev:
        m, it = meta[j], items[meta[j]["item_id"]]
        k, z, (lo, hi) = models[m["seed"]][m["group"]], m["scale"], it["allowed"]
        y, y0, c, c0 = (m[n] / z for n in ("y", "y_prev", "c", "c_prev"))
        miss.append(gap(it, m["y"]) > 0)
        hit.append(float(gap(it, m["y_next"]) == 0))
        q.append(float(k.p_hit(k.rewrite_mean(y, y0, c), (lo - .5) / z, np.inf if hi is None else (hi + .5) / z)))
        v3.append(float(k.p_copy(c, c0, y, m["mode"], m["turn"] == 2)))
    miss, hit, q = np.array(miss), np.array(hit), np.array(q)
    p["v3"] = np.array(v3)
    keys = np.array([meta[j]["prompt_key"] for j in ev])
    turn, seed = np.array([meta[j]["turn"] for j in ev]), np.array([meta[j]["seed"] for j in ev])
    chance = {n: np.clip((1 - v) * q, 0.005, 0.995) for n, v in p.items()}
    l = {n: A.loss(v, hit, "copy")[miss] for n, v in chance.items()}
    report = {"tag": args.tag, "layer": pick["layer"], "n": int(miss.sum()), "hit_rate": float(hit[miss].mean()), "loss": {}, "pairs": {}}
    print(f"{args.tag}: {miss.sum()} turns after a miss, hit rate {hit[miss].mean():.3f}")
    for n, v in l.items():
        per = [float(v[seed[miss] == s].mean()) for s in a1["seeds"]]
        report["loss"][n] = {"mean": float(np.mean(per)), "sd": float(np.std(per, ddof=1)), "mean_chance": float(chance[n][miss].mean()),
                             "auc": A.auc(chance[n][miss], hit[miss])}
        print(f"  {n:9s} hit log loss {np.mean(per):.4f} ± {np.std(per, ddof=1):.4f}  mean chance {chance[n][miss].mean():.3f}  auc {report['loss'][n]['auc']:.3f}")
    for a, b in (("states", "external"), ("states", "v3"), ("external", "none"), ("states", "none")):
        d = l[a] - l[b]
        report["pairs"][f"{a} - {b}"] = {"difference": float(d.mean()), "ci95": A.boot(d, keys[miss])}
        print(f"  {a} - {b}: {d.mean():+.4f} {np.round(A.boot(d, keys[miss]), 4)}")
    report["by_turn"] = {}
    for k in range(2, 6):
        z = miss & (turn == k)
        report["by_turn"][k] = {"n": int(z.sum()), "hit": float(hit[z].mean()), "copied": float(t[ev][z].mean()),
                                **{f"hit_{n}": float(chance[n][z].mean()) for n in p}, **{f"p_{n}": float(p[n][z].mean()) for n in p}}
        print("  turn", k, {a: round(b, 3) for a, b in report["by_turn"][k].items()})

    v = {n: np.array([meta[j][n] / meta[j]["scale"] for j in ev]) for n in ("y", "c", "y_next")}
    g = np.array([meta[j]["group"] for j in ev])
    ok = (t[ev] == 0) & (np.max([v["y"], v["y_next"]], 0) < 3)
    cut = np.quantile(p["states"][ok], [1 / 3, 2 / 3])
    band = np.digitize(p["states"], cut)
    rng, rows = np.random.default_rng(0), []
    boots = []
    f = {n: x[ok] for n, x in v.items()}
    for idx in boot_rows(keys[ok], 500, rng):
        boots.append([slopes(*(f[n][idx][band[ok][idx] == b] for n in ("y", "c", "y_next")), g[ok][idx][band[ok][idx] == b]) for b in range(3)])
    boots = np.array(boots)
    for b in range(3):
        z = ok & (band == b)
        est, ci = slopes(v["y"][z], v["c"][z], v["y_next"][z], g[z]), np.percentile(boots[:, b], [2.5, 97.5], 0)
        rows.append({"n": int(z.sum()), "p": float(p["states"][z].mean()), "a": [float(est[0]), *ci[:, 0].tolist()], "B": [float(est[1]), *ci[:, 1].tolist()]})
        print(f"  rewrites, p third {b}: n {z.sum()} p {rows[-1]['p']:.2f} a {np.round(rows[-1]['a'], 2)} B {np.round(rows[-1]['B'], 2)}")
    r = boots[:, 2, 1] / boots[:, 0, 1]
    report["rewrites_by_p"] = {"bands": rows, "B high/low": [rows[2]["B"][0] / rows[0]["B"][0], *np.percentile(r, [2.5, 97.5]).tolist()]}
    print("  B high p / low p:", np.round(report["rewrites_by_p"]["B high/low"], 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
