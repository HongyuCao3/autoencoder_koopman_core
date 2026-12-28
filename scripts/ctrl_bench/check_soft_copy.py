#!/usr/bin/env python3
"""Is copying a clean switch? Within each subtask, compare rewritten replies with low and high copy probability.

Follow-up to plug_in_activations.py, whose bands mix subtasks. Splits every subtask at its own median p (states probe
of A1), fits (a, B) per subtask and half, and averages subtasks equally. Also measures how much of the previous reply
survives in a rewrite: share of its word 5-grams present in the new reply.
"""
import argparse, json, pathlib
import numpy as np
import analyze_activations as A
import common as C
from plug_in_activations import boot_rows, slopes

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=pathlib.Path, required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--out", type=pathlib.Path, required=True)
ap.add_argument("--p", type=pathlib.Path, required=True, help="cache of the copy probabilities (.npy)")
a = ap.parse_args()
dirs = [a.root / f"activations_{a.tag}_s{s}" for s in range(3)]
meta = [json.loads(x) for d in dirs for x in (d / "meta.jsonl").open()]
fit = np.array([m["arm"] == "excite" for m in meta]); t = np.array([float(m["copied"]) for m in meta])
if not a.p.exists():  # first call: the A1 states probe on every row
    pick = json.loads(pathlib.Path(f"results/koopman_theory/a1_{a.tag}.json").read_text())["copy"]["states"]
    H = np.concatenate([np.load(d / "states.npy", mmap_mode="r")[pick["layer"]] for d in dirs])
    X = np.hstack([A.external(meta, sorted({m["group"] for m in meta})), A.components(H, fit, 64)[:, :pick["components"]]])
    np.save(a.p, A.fit_predict(X[fit], t[fit], X, pick["ridge"], "copy"))
    raise SystemExit("copy probabilities saved; run again")
p = np.load(a.p)
assert len(p) == len(meta)
text = {}
for s in range(3):
    for x in (C.run_dir(C.OUT_ROOT, a.tag, "random", s) / "rows.jsonl").open():
        r = json.loads(x); text[s, r["item_id"], r["turn"]] = r["text"]
grams = lambda s: {tuple(s[i:i + 5]) for i in range(len(s) - 4)}
def kept(m):
    old, new = (grams(text[m["seed"], m["item_id"], k].split()) for k in (m["turn"] - 1, m["turn"]))
    return len(old & new) / len(old) if old else np.nan
z = {n: np.array([m[n] / m["scale"] for m in meta]) for n in ("y", "c", "y_next")}
g, key = np.array([m["group"] for m in meta]), np.array([m["prompt_key"] for m in meta])
ok = ~fit & (t == 0) & (np.maximum(z["y"], z["y_next"]) < 3)
rep, W = {}, {"low": [], "high": []}
rng = np.random.default_rng(0); B = 200; draws = {"low": [], "high": []}
for q in sorted(set(g[ok])):
    i = np.flatnonzero(ok & (g == q)); hi = p[i] > np.median(p[i]); row = {}
    if min(hi.sum(), (~hi).sum()) < 100: continue
    for name, j in (("low", i[~hi]), ("high", i[hi])):
        f = lambda j: slopes(z["y"][j], z["c"][j], z["y_next"][j], g[j])
        e, bs = f(j), np.array([f(j[k]) for k in boot_rows(key[j], B, rng)])
        k = np.array([kept(meta[x]) for x in j]); lo, up = np.percentile(bs[:, 1], [2.5, 97.5])
        row[name] = {"n": len(j), "p": float(p[j].mean()), "a": float(e[0]), "B": float(e[1]), "B_ci95": [float(lo), float(up)], "kept": float(np.nanmean(k))}
        W[name].append(e); draws[name].append(bs)
    rep[q] = row
    print(f"{a.tag} {q:24s}", *[f"{n}: n {v['n']} p {v['p']:.2f} a {v['a']:+.2f} B {v['B']:.2f} [{v['B_ci95'][0]:.2f},{v['B_ci95'][1]:.2f}] kept {v['kept']:.2f}" for n, v in row.items()], sep=" | ", flush=True)
m = {n: np.mean(W[n], 0) for n in W}; d = {n: np.mean(draws[n], 0) for n in W}
for j, n in ((1, "B"), (0, "a")):
    x = d["high"][:, j] - d["low"][:, j]; rep["mean " + n] = [float(m["low"][j]), float(m["high"][j]), *np.percentile(x, [2.5, 97.5]).tolist()]
    print(f"{a.tag} subtasks equally weighted, {n}: low {m['low'][j]:.2f} high {m['high'][j]:.2f} difference {m['high'][j]-m['low'][j]:+.2f} {np.percentile(x,[2.5,97.5]).round(2)}")
with a.out.open("x") as fh: json.dump(rep, fh, indent=1)
