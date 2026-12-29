#!/usr/bin/env python3
"""How much could planning gain over one step ahead, inside the fitted copy-rewrite model? No LLM, CPU only, read-only.

For every eval prompt whose first reply missed, dynamic programming over (reading, previous reading, last command, copy
mode) gives the chance of landing in range by turn 5 under the best policy, the one-step (greedy) policy and restating.
Theory T4: with M_t, m_t the largest and smallest best one-step chance over states reachable at turn t, and h1 the best
chance at the known first state, best - greedy <= (1-h1) [prod(1-m_t) - prod(1-M_t)] <= (1-h1) sum_t (M_t - m_t).
Readings are binned: cells are quantiles of simulated missed readings; the target interval is a cell of its own and the
first reading is kept exact. All policies share the bins. --check compares greedy with simulation on the unbinned model
and repeats the calculation with finer bins.
"""
import argparse, collections, json, pathlib
import numpy as np
import common as C
from run_v3 import prepare_confirm, group_of, gap

LEFT = C.TURNS - 1      # corrections: turns 2..5


def limits(it):
    s, (lo, hi) = C.scale(it), it["allowed"]
    return (lo - .5) / s, np.inf if hi is None else (hi + .5) / s


def commands(it):
    """Scaled candidates, nearest the target first, so that argmax breaks ties as the controller does."""
    return np.array(sorted(C.candidates(it), key=lambda c: abs(c - C.aim(it)))) / C.scale(it)


def simulate(m, cand, y1, prev, lo, hi, policy, rng, n):
    """Unbinned rollout; returns (share that landed in range, missed readings)."""
    y, y0 = np.full(n, y1), np.full(n, y1); mode, alive = np.zeros(n, bool), np.ones(n, bool); prev = np.full(n, prev); seen = []
    for t in range(LEFT):
        if policy == "random":
            c = rng.choice(cand, n)
        else:
            h = (1 - m.p_copy(cand[None], prev[:, None], y[:, None], mode[:, None], t == 0)) * m.p_hit(m.rewrite_mean(y[:, None], y0[:, None], cand[None]), lo, hi)
            c = cand[h.round(12).argmax(1)]
        cp = rng.random(n) < m.p_copy(c, prev, y, mode, t == 0)
        new = np.where(cp, y, m.rewrite_mean(y, y0, c) + rng.choice(m.residuals, n))
        alive &= ~((new >= lo) & (new <= hi)); y0, y, mode, prev = y, new, cp, c
        seen.append(new[(new < lo) | (new > hi)])
    return 1 - alive.mean(), np.concatenate(seen)


def bins(x, lo, hi, n):
    """Edges and representatives; the target interval sits between the two groups of cells."""
    E, R = [], []
    for z in (x[x < lo], x[x > hi]):
        k = max(4, round(n * len(z) / max(len(x), 1))) if len(z) else 1
        e = np.unique(np.quantile(z, np.linspace(0, 1, k + 1)[1:-1])) if len(z) else np.array([])
        lab = np.searchsorted(e, z)
        full = [j for j in range(len(e) + 1) if (lab == j).any()]
        e = e[[j for j in full[:-1]]] if len(full) > 1 else np.array([])
        lab = np.searchsorted(e, z)
        E.append(e); R.append([np.median(z[lab == j]) for j in range(len(e) + 1)] if len(z) else None)
    if R[0] is None: R[0] = [lo - 1e-3]
    if R[1] is None: R[1] = [hi + 1e-3] if np.isfinite(hi) else []
    return np.concatenate([E[0], [lo], [hi] if np.isfinite(hi) else [], E[1] if np.isfinite(hi) else []]), len(R[0]), np.array([*R[0], *R[1]])


def solve(m, cand, y1, prev, lo, hi, x, n):
    edges, target, rep = bins(x, lo, hi, n)
    Y = np.append(rep, y1); G, nc = len(rep), len(cand)

    def move(y, y0):                                    # -> chance of the target, chance of each missed cell
        mean = m.rewrite_mean(y, y0, cand)
        cdf = np.searchsorted(m.residuals, edges - mean[..., None], "right") / len(m.residuals)
        P = np.diff(cdf, axis=-1, prepend=0., append=1.)
        return P[..., target], np.delete(P, target, -1)
    q, T = move(Y[:, None, None], Y[None, :, None])     # (y, y0, c), (y, y0, c, cell)
    p = m.p_copy(cand, cand[:, None, None], Y[:, None, None, None], np.array([False, True])[:, None], False)   # (y, last c, mode, c)
    h = (1 - p)[:, None] * q[:, :, None, None]          # (y, y0, last c, mode, c)
    best, greedy = h.max(-1), h.round(12).argmax(-1)
    q1, T1 = move(np.array([y1])[:, None], np.array([y1])[:, None]); q1, T1 = q1[0], T1[0]
    p1 = m.p_copy(cand, prev, y1, False, True); h1 = (1 - p1) * q1; g1 = h1.round(12).argmax()

    value, V = {}, {k: np.zeros(best.shape) for k in ("best", "greedy", "restate")}
    for k in V:
        for left in range(LEFT):
            v, final = V[k], left == LEFT - 1
            if final:
                Q = p1 * v[G, G, np.arange(nc), 1] + (1 - p1) * (q1 + np.einsum("ck,kc->c", T1, v[:G, G, :, 0]))
                value[k] = float({"best": Q.max(), "greedy": Q[g1], "restate": Q[0]}[k]); break
            go = q + np.einsum("ijck,kic->ijc", T, v[:G, :, :, 0], optimize=True)
            stay = v[np.arange(G + 1), np.arange(G + 1), :, 1]
            Q = p[:, None] * stay[:, None, None, None] + (1 - p)[:, None] * go[:, :, None, None]
            V[k] = Q.max(-1) if k == "best" else Q[..., 0] if k == "restate" else np.take_along_axis(Q, greedy[..., None], -1)[..., 0]
    # states reachable under any commands (for the bound) and the greedy policy's visits (for a typical spread)
    R = np.zeros(best.shape, bool); W = np.zeros(best.shape)
    R[:G, G, :, 0] = T1.T > 0; R[G, G, :, 1] = p1 > 0
    W[:G, G, g1, 0] = (1 - p1[g1]) * T1[g1]; W[G, G, g1, 1] = p1[g1]
    M, lowest, typical = [], [], []
    onehot = np.eye(nc)[greedy]
    for t in range(LEFT - 1):
        M.append(best[R].max()); lowest.append(best[R].min())
        o = best[W > 0].argsort(); w = W[W > 0][o].cumsum(); w /= w[-1]; b = best[W > 0][o]
        typical.append(b[np.searchsorted(w, .95 - 1e-12)] - b[np.searchsorted(w, .05)])
        r = R.any((2, 3)); R2 = np.zeros_like(R); W2 = np.zeros_like(W); i = np.arange(G + 1)
        R2[:G, :, :, 0] = np.einsum("ij,ijck->kic", r.astype(float), (T > 0).astype(float), optimize=True) > 0
        R2[i, i, :, 1] = r.any(1)[:, None]
        flow = W[..., None] * onehot
        W2[:G, :, :, 0] = np.einsum("ijc,ijck->kic", (flow * (1 - p)[:, None]).sum((2, 3)), T, optimize=True)
        W2[i, i, :, 1] = (flow * p[:, None]).sum((1, 2, 3))
        R, W = R2, W2
    M, lowest = np.array(M), np.array(lowest); h0 = float(h1.max())
    bound = (1 - h0) * (np.prod(1 - lowest) - np.prod(1 - M))
    assert value["best"] >= value["greedy"] - 1e-9 and value["best"] - value["greedy"] <= bound + 1e-9
    return {**value, "eta": float((M - lowest).max()), "typical": float(np.max(typical)), "bound": float(bound), "h1": h0}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True); ap.add_argument("--out", type=pathlib.Path); ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--check", type=int, default=0, help="only this many prompts per seed, against simulation and finer bins")
    a = ap.parse_args()
    if a.out and a.out.exists(): raise FileExistsError(a.out)
    read = lambda arm, s: [json.loads(x) for x in (C.run_dir(C.OUT_ROOT, "v3_" + a.model, arm, s) / "rows.jsonl").open()]
    base = [i for i in C.load_items(C.REPO / "datasets/ctrl_bench/v1/items.jsonl", None, None) if i["split"] == "eval"]
    seeds, prompts, spec = [], [], {}
    for s in range(3):
        items, models, _ = prepare_confirm(base, s, a.model); sw = models[0]["switched"]
        spec[s] = {g: [*m.K.tolist(), m.B] for g, m in sw.items()}
        first = {r["item_id"]: r["y"] for r in read("switch_h1", s) if r["turn"] == 1}
        todo = [it for it in items if gap(it, first[it["item_id"]])]
        if a.check: todo = [todo[i] for i in np.linspace(0, len(todo) - 1, a.check).astype(int)]
        rows = []
        for n, it in enumerate(todo):
            m, cand, sc = sw[group_of(it)], commands(it), C.scale(it); lo, hi = limits(it)
            arg = (m, cand, first[it["item_id"]] / sc, it["reference"] / sc, lo, hi)
            x = simulate(*arg, "random", np.random.default_rng([s, n]), 1000)[1]
            r = {"item": it["item_id"], "column": it["column"], "group": group_of(it), **solve(*arg, x, a.bins)}
            if a.check:
                f = solve(*arg, x, 2 * a.bins)
                r.update(sim=simulate(*arg, "greedy", np.random.default_rng([7, s, n]), 20000)[0], fine_gain=f["best"] - f["greedy"], fine_greedy=f["greedy"])
            rows.append(r)
        prompts += [{**r, "seed": s} for r in rows]
        if a.check: continue
        # all prompts, columns weighted equally, a prompt already in range counts as no gain
        n_col = collections.Counter(it["column"] for it in items)
        w = np.array([1 / n_col[r["column"]] / len(n_col) for r in rows]); v = lambda k: np.array([r[k] for r in rows])
        hit = {arm: {r["item_id"]: r["gap"] == 0 for r in read(arm, s) if r["delivered"]} for arm in ("switch_enum", "switch_h1", "fixed_target")}
        col = {it["item_id"]: it["column"] for it in items}
        obs = {k: sum(z / n_col[col[i]] / len(n_col) for i, z in h.items()) for k, h in hit.items()}
        seeds.append({"model: best - greedy": w @ (v("best") - v("greedy")), "model: greedy - restate": w @ (v("greedy") - v("restate")), "T4 bound": w @ v("bound"),
                      "measured: enum - h1": obs["switch_enum"] - obs["switch_h1"], "measured: h1 - restate": obs["switch_h1"] - obs["fixed_target"],
                      "eta, median prompt": np.median(v("eta")), "typical spread, median prompt": np.median(v("typical")),
                      "gain, 95th percentile prompt": np.quantile(v("best") - v("greedy"), .95), "gain, largest": (v("best") - v("greedy")).max(), "missed first": len(rows)})
    if a.check:
        g = lambda k: np.array([r[k] for r in prompts])
        print(a.model, len(prompts), "greedy: bins - simulation mean", (g("greedy") - g("sim")).mean().round(4), "abs", np.abs(g("greedy") - g("sim")).mean().round(4),
              "| fine bins - simulation", (g("fine_greedy") - g("sim")).mean().round(4), "| gain", (g("best") - g("greedy")).mean().round(4), "fine", g("fine_gain").mean().round(4)); return
    table = {k: [float(np.mean([x[k] for x in seeds])), float(np.std([x[k] for x in seeds], ddof=1))] for k in seeds[0]}
    for k, (mu, sd) in table.items(): print(f"{a.model} {k:32s} {mu:+.4f} ± {sd:.4f}")
    for g in sorted(spec[0]):
        K = np.array([spec[s][g] for s in range(3)]); print(f"  {g:26s} a1 {K[:, 0].round(2)} a2 {K[:, 1].round(2)} B {K[:, 2].round(2)}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x") as f: json.dump({"summary": table, "seeds": seeds, "rewrite_K_B": spec, "prompts": prompts, "bins": a.bins, **C.provenance()}, f, indent=1)


if __name__ == "__main__":
    main()
