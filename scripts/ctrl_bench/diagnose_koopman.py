#!/usr/bin/env python3
"""What limits the controller: authority, noise or copying? Read-only on stored runs, zero GPU, exploratory.

--part matrices  spectrum, steady-state gain and authority of the fitted operator, against its noise and tolerance
--part pairs     the same for v4: singular values of B, and predicted against real hits on the development prompts
--part tries     what independent rewrites from turn 1 would solve, against what the stored loops solved
--part actuator  which command moves the number of unique words (v4 excite; needs no text)
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

import common as C  # noqa: E402
import run_v3 as V3  # noqa: E402
from koopman_ae.switched_koopman import fit_huber  # noqa: E402

COMMAND_SD = 0.26  # of nine even candidates over +/- 40%


def trajectories(tag: str, arm: str, seed: int) -> dict[str, dict[int, dict]]:
    t: dict = collections.defaultdict(dict)
    for line in (C.run_dir(C.OUT_ROOT, tag, arm, seed) / "rows.jsonl").open():
        r = json.loads(line)
        t[r["item_id"]][r["turn"]] = r
    return t


def limits(item: dict) -> tuple[float, float]:
    lo, hi = item["allowed"]
    return (lo - 0.5) / C.scale(item), np.inf if hi is None else (hi + 0.5) / C.scale(item)


def matrices(tag: str) -> None:
    """Per column: rewritten replies only, all three excite seeds. `best` places the mean freely; `grid` obeys the candidates."""
    items = {it["item_id"]: it for it in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None)}
    rows = [r for s in range(3) for t in [trajectories(tag, "excite", s)] for r in V3.switched_rows([x for v in t.values() for x in v.values()])]
    runs = {(a, s): trajectories(f"v3_{tag}", a, s) for a in ("fixed_target", "kompas", "switch_enum") for s in range(3)}
    checked: dict = collections.defaultdict(list)
    for g in sorted({r["group"] for r in rows}):
        m = [r for r in rows if r["group"] == g and not r["copied"]]
        th, res = fit_huber(np.array([[r["y"], r["y_prev"], r["c"], 1.0] for r in m]), np.array([r["y_next"] for r in m]))
        rho = np.abs(np.linalg.eigvals([[th[0], th[1]], [1, 0]])).max()
        noise, shift = 1.4826 * float(np.median(np.abs(res))), np.linspace(-0.8, 0.8, 161)[:, None]
        best, grid = [], []
        for t in (runs["kompas", s] for s in range(3)):
            for i, v in t.items():
                it = items[i]
                if V3.group_of(it) != g or len(v) == 1:
                    continue
                lo, hi = limits(it)
                best.append(((1 + shift + res >= lo) & (1 + shift + res <= hi)).mean(1).max())
                aimed, y = {**it, "target": v[1]["target"]}, v[1]["y"] / C.scale(it)
                mu = (th[0] + th[1]) * y + th[2] * np.array(C.candidates(aimed))[:, None] / C.scale(it) + th[3]
                grid.append(((mu + res >= lo) & (mu + res <= hi)).mean(1).max())
        line = f"{g:24s} rho {rho:.2f} B {th[2]:.2f} DC {th[2] / (1 - th[0] - th[1]):.2f} noise {noise:.3f} B*sd(c)/noise {COMMAND_SD * th[2] / max(noise, 1e-3):6.1f}"
        line += f" best {np.mean(best):.2f} grid {np.mean(grid):.2f}" if best else ""
        for a in ("fixed_target", "kompas", "switch_enum"):
            steps = [(v[k - 1]["text"] == v[k]["text"], v[k]["gap"] == 0) for s in range(3) for i, v in runs[a, s].items()
                     if V3.group_of(items[i]) == g for k in range(2, max(v) + 1)]
            fresh = [h for c, h in steps if not c]
            said = []
            for s in range(3):
                for i, v in runs[a, s].items():
                    for k in range(2, max(v) + 1):
                        if V3.group_of(items[i]) == g and v[k - 1]["text"] != v[k]["text"]:
                            (lo, hi), z = limits(items[i]), C.scale(items[i])
                            mu = th @ [v[k - 1]["y"] / z, v.get(k - 2, v[k - 1])["y"] / z, v[k]["command"] / z, 1.0]
                            said.append(((mu + res >= lo) & (mu + res <= hi)).mean())
            if len(fresh) >= 10:
                checked[a].append((np.mean(said), np.mean(fresh)))
            line += f" | {a} copy {np.mean([c for c, _ in steps]):.2f} hit/rewrite {np.mean(fresh) if fresh else np.nan:.2f} (predicted {np.mean(said) if said else np.nan:.2f})"
        print(line)
    for a, v in checked.items():
        x = np.array(v)
        print(f"{a}: predicted vs real hit/rewrite over {len(x)} columns with 10+ rewrites: r {np.corrcoef(x.T)[0, 1]:.2f}, "
              f"mean predicted {x[:, 0].mean():.2f}, real {x[:, 1].mean():.2f}, mean |error| {np.abs(x[:, 0] - x[:, 1]).mean():.2f}")


def pairs() -> None:
    import run_v4 as V4
    items = {it["item_id"]: it for it in C.load_items(V4.ITEMS, None, None)}
    rows = [{**r, "item": i} for s in range(3) for i, v in trajectories("v4_qwen3_4b", "excite", s).items() for r in V4.transitions(list(v.values()))]
    rng = np.random.default_rng(0)

    def fit(m):
        X, Y = np.array([[*r["y"], *r["y_prev"], *r["c"], 1.0] for r in m]), np.array([r["y_next"] for r in m])
        th = np.column_stack([fit_huber(X, Y[:, k])[0] for k in range(2)])
        return th, Y - X @ th

    def numbers(th, res):
        A = np.block([[th[:2].T, th[2:4].T], [np.eye(2), np.zeros((2, 2))]])
        white = np.linalg.inv(np.linalg.cholesky(np.cov(res.T))) @ th[4:6].T * COMMAND_SD
        return np.r_[np.abs(np.linalg.eigvals(A)).max(), np.linalg.svd(th[4:6].T)[1], np.linalg.svd(white)[1]]
    for g in ("pairs_WS", "pairs_WU"):
        by = collections.defaultdict(list)
        for r in rows:
            if r["group"] == g and not r["copied"]:
                by[r["item"]].append(r)
        ids = list(by)
        th, res = fit([r for v in by.values() for r in v])
        boot = [numbers(*fit([r for k in rng.integers(len(ids), size=len(ids)) for r in by[ids[k]]])) for _ in range(200)]
        lo, hi = np.quantile(boot, [.025, .975], 0)
        print(g, "B", th[4:6].T.round(2).tolist(), *[f"{n} {e:.2f} [{a:.2f}, {b:.2f}]" for n, e, a, b in
              zip(("rho", "sigma1(B)", "sigma2(B)", "signal/noise 1", "signal/noise 2"), numbers(th, res), lo, hi)])
        for a in ("fixed_target", "dither", "kompas2", "decoupled", "joint"):
            off, err, said, real, edge = [], [], [], [], []
            for s in range(3):
                for i, v in trajectories("v4dev_qwen3_4b", a, s).items():
                    if v[1]["column"] != g:
                        continue
                    parts, z = items[i]["parts"], np.array([C.scale(p) for p in items[i]["parts"]])
                    lim = np.array([limits(p) for p in parts]).T
                    grid = [C.candidates({**p, "target": t}) for p, t in zip(parts, v[1]["target"])]
                    for k in range(2, max(v) + 1):
                        if v[k - 1]["text"] == v[k]["text"]:
                            continue
                        before = v.get(k - 2, v[k - 1])
                        mu = np.r_[v[k - 1]["y"] / z, before["y"] / z, v[k]["command"] / z, 1.0] @ th
                        off.append(mu - np.array(v[1]["target"]) / z)
                        err.append(v[k]["y"] / z - mu)
                        said.append(((mu + res >= lim[0]) & (mu + res <= lim[1])).all(1).mean())
                        real.append(v[k]["score"] == 1)
                        edge.append([c in (min(q), max(q)) for c, q in zip(v[k]["command"], grid)])
            err = np.array(err)
            print(f"  {a:12s} rewrites {len(real)} predicted mean - target {np.median(off, 0).round(2)} error median {np.median(err, 0).round(2)} "
                  f"sd {(1.4826 * np.median(np.abs(err - np.median(err, 0)), 0)).round(2)} at grid edge {np.mean(edge, 0).round(2)} "
                  f"hit/rewrite predicted {np.mean(said):.3f} real {np.mean(real):.3f}")


def tries(tag: str, arms: list[str]) -> None:
    """Turn 2 of the three seeds = three independent rewrites. P(hit within 3) needs only E[h], E[h^2], E[h^3] per prompt.
    Prompts solved at turn 1 in some seed are dropped; seeds also differ in turn 1, so this favours restarts."""
    base = [trajectories(tag, arms[0], s) for s in range(3)]
    keep = [i for i in base[0] if all(len(b[i]) > 1 for b in base)]
    column = np.array([base[0][i][1]["column"] for i in keep])
    ok = lambda r: r["score"] == 1 if "score" in r else r["gap"] == 0  # noqa: E731
    out: dict = {}
    for a in arms:
        t = [trajectories(tag, a, s) for s in range(3)]
        h = np.array([[ok(t[s][i][2]) for s in range(3)] for i in keep], float)
        loop = np.array([[any(ok(r) for k, r in t[s][i].items() if 2 <= k <= 4) for s in range(3)] for i in keep], float).mean(1)
        out[a] = loop, h.max(1)  # max over three independent draws is unbiased for P(hit within 3)
    rng = np.random.default_rng(0)
    for c in [*np.unique(column), "all"]:
        w = np.flatnonzero((column == c) | (c == "all"))
        line = f"{c:12s} n {len(w):3d}"
        for a, (loop, again) in out.items():
            boot = (again - loop)[w][rng.integers(len(w), size=(2000, len(w)))].mean(1)
            line += f" | {a} loop {loop[w].mean():.2f} restarts {again[w].mean():.2f} diff [{np.quantile(boot, .025):+.2f}, {np.quantile(boot, .975):+.2f}]"
        print(line)
    a, b = arms[-1], arms[0]
    d = (out[a][1] - out[b][1])
    boot = d[rng.integers(len(d), size=(2000, len(d)))].mean(1)
    print(f"with restarts, {a} - {b}: {d.mean():+.3f} [{np.quantile(boot, .025):+.3f}, {np.quantile(boot, .975):+.3f}]")


def actuator() -> None:
    """Log change of unique words on log(command / reading) for both commands; bootstrap over prompts."""
    by = collections.defaultdict(list)
    for s in range(3):
        for i, v in trajectories("v4_qwen3_4b", "excite", s).items():
            for k in range(1, max(v)):
                p, q = v[k], v[k + 1]
                if p["column"] == "pairs_WU" and p["text"] != q["text"] and min(p["y"] + q["y"]) > 0:
                    by[i].append([np.log(q["y"][1] / p["y"][1]), *np.log(np.array(q["command"]) / p["y"]), 1.0, np.log(q["y"][0] / p["y"][0])])
    g, rng = [np.array(v) for v in by.values()], np.random.default_rng(0)
    fit = lambda a: np.r_[np.linalg.lstsq(a[:, 1:4], a[:, 0], rcond=None)[0][:2], np.polyfit(a[:, 4], a[:, 0], 1)[0]]  # noqa: E731
    boot = np.array([fit(np.concatenate([g[k] for k in rng.integers(len(g), size=len(g))])) for _ in range(500)])
    for n, e, lo, hi in zip(("words command", "unique-words command", "growth of unique with words"), fit(np.concatenate(g)), *np.quantile(boot, [.025, .975], 0)):
        print(f"unique words, elasticity to {n}: {e:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    d = boot[:, 0] - boot[:, 1]
    print(f"words command minus unique-words command [{np.quantile(d, .025):+.2f}, {np.quantile(d, .975):+.2f}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["matrices", "pairs", "tries", "actuator"], required=True)
    ap.add_argument("--tag", default="qwen3_4b")
    ap.add_argument("--arms", nargs="+", default=["fixed_target", "dither", "switch_enum", "kompas"])
    args = ap.parse_args()
    {"matrices": lambda: matrices(args.tag), "pairs": pairs, "tries": lambda: tries(args.tag, args.arms), "actuator": actuator}[args.part]()


if __name__ == "__main__":
    main()
