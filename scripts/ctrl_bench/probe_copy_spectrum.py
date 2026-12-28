#!/usr/bin/env python3
"""Does the copy-rewrite operator, fitted on random requests only, foresee the stall of open-loop requests?

Exploratory, read-only, no LLM. From the first reading alone it rolls the operator forward under the requests of
`fixed_target` and `dither` (v3 formal runs, prompts never used for fitting) and compares, turn by turn, the hazard
P(in range | not yet in range) and the share of verbatim copies. Rivals: `rewrite` = same model with p = 0;
`arx` = one affine model fitted on all transitions, copies included.
Second part: with a constant request, theory gives lag-1 slope p + (1-p) a and request gain (1-p) B.
"""
import argparse, collections, json, pathlib
import numpy as np
import common as C
from run_v3 import prepare_confirm, dither_command, switched_rows, group_of, gap
from koopman_ae.switched_koopman import fit_huber

S = 400


def read(tag, arm, s):
    return [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, tag, arm, s) / "rows.jsonl").open()]


def roll(kind, m, arx, it, y1, arm, rng):
    s = C.scale(it); lo, hi = it["allowed"]
    lo, hi = (lo - .5) / s, np.inf if hi is None else (hi + .5) / s
    y = np.full(S, y1 / s); y0 = y.copy(); mode = np.zeros(S, bool); alive = np.ones(S, bool); prev = it["reference"] / s
    out = []
    for t in range(2, 6):
        c = (C.aim(it) if arm == "fixed_target" else dither_command(it, t)) / s
        if kind == "arx":
            th, res = arx; new = th[0] * y + th[1] * y0 + th[2] * c + th[3] + rng.choice(res, S); cp = np.zeros(S, bool)
        else:
            cp = rng.random(S) < m.p_copy(c, prev, y, mode, t == 2) if kind == "switch" else np.zeros(S, bool)
            new = np.where(cp, y, m.rewrite_mean(y, y0, c) + rng.choice(m.residuals, S))
        hit = (new >= lo) & (new <= hi)
        out.append((alive.sum() / S, (alive & hit).sum() / S, (alive & cp).sum() / S))
        alive &= ~hit; y0, y, mode, prev = y, new, cp, c
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(); rep = {}
    base = [i for i in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None) if i["split"] == "eval"]
    tot = collections.defaultdict(list)
    for s in range(3):
        items, models, _ = prepare_confirm(base, s, a.model); it = {i["item_id"]: i for i in items}
        rows = switched_rows(read(a.model, "excite", s)); arx = {}
        for g in {r["group"] for r in rows}:
            x = [r for r in rows if r["group"] == g]
            arx[g] = fit_huber(np.array([[r["y"], r["y_prev"], r["c"], 1.] for r in x]), np.array([r["y_next"] for r in x]))
        sw = models[0]["switched"]
        for arm in ("fixed_target", "dither"):
            T = collections.defaultdict(dict)
            for r in read("v3_" + a.model, arm, s): T[r["item_id"]][r["turn"]] = r
            obs = np.zeros((4, 3)); pred = {k: np.zeros((4, 3)) for k in ("switch", "rewrite", "arx")}
            rng = np.random.default_rng(s)
            for i, t in T.items():
                if gap(it[i], t[1]["y"]) == 0: continue
                for k in range(2, 6):
                    if k in t: obs[k - 2] += (1, gap(it[i], t[k]["y"]) == 0, t[k]["text"] == t[k - 1]["text"])
                for kind in pred: pred[kind] += np.array(roll(kind, sw[group_of(it[i])], arx[group_of(it[i])], it[i], t[1]["y"], arm, rng))
            for name, z in (("observed", obs), *pred.items()):
                tot[arm, name].append((z[:, 1] / z[:, 0], z[:, 2] / z[:, 0], z[:, 1].cumsum() / z[0, 0]))
        # spectrum: reading minus item-free group terms; same-request transitions of the constant-request arm
        for r in switched_rows(read("v3_" + a.model, "fixed_target", s)):
            if r["first"] or r["group"].startswith("collie_Para"): continue
            m = sw[r["group"]]; p = float(m.p_copy(r["c"], r["c_prev"], r["y"], r["mode"], False))
            tot["spec"].append((r["group"], r["y"], r["y_prev"], r["y_next"], p, m.K[0], m.K[1], r["copied"]))
    for (k, v) in tot.items():
        if k == "spec": continue
        q = np.array(v); mu, sd = q.mean(0), q.std(0, ddof=1); rep["/".join(k)] = {n: {"mean": mu[j].tolist(), "sd": sd[j].tolist()} for j, n in enumerate(("hazard", "copied", "cumulative"))}
        print(f"{a.model} {k[0]:12s} {k[1]:8s} hazard", mu[0].round(3), "copied", mu[1].round(2), "cum", mu[2].round(3), "sd", sd[2].round(3))
    g = np.array([x[0] for x in tot["spec"]]); X = np.array([x[1:] for x in tot["spec"]], float)
    print("group  n  observed lag-1 slope | theory p+(1-p)a | rewrite-only a  (|y|<3)")
    for name in sorted(set(g)):
        z = X[(g == name) & (np.abs(X[:, :3]) < 3).all(1)]
        if len(z) < 40 or z[:, 0].std() < .02: continue
        slope = np.polyfit(z[:, 0], z[:, 2], 1)[0]; p = z[:, 3].mean(); al = (z[:, 4] + z[:, 5]).mean()
        rep["slope/" + name] = [len(z), slope, p + (1 - p) * al, al, p, z[:, 6].mean()]
        print(f"{name:28s} {len(z):4d} {slope:.2f} | {p + (1 - p) * al:.2f} | {al:.2f}   p pred {p:.2f} obs {z[:, 6].mean():.2f}")
    with a.out.open("x") as f: json.dump(rep, f, indent=1)


main()
