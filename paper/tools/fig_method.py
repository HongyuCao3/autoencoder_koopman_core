#!/usr/bin/env python3
"""One real conversation. Reads paper/figs/method_example.json (export_method_example.py); writes paper/figs/fig_method_example.pdf.

Not used in the paper since 2026-12-30: it shows experimental data, so the method figure is now tools/fig_explainer.py.

Drawn at print size (6.5 in), so font sizes are the printed ones.
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = pathlib.Path(__file__).resolve().parents[1] / "figs"
D = json.loads((HERE / "method_example.json").read_text())
BLUE, ORANGE, GREEN, INK, MUTED, PALE = "#257de0", "#f47230", "#00866b", "#191919", "#666666", "#f4f5f7"
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "pdf.fonttype": 42, "legend.frameon": False, "mathtext.fontset": "cm"})
fig = plt.figure(figsize=(6.5, 4.1))


def title(x, y, s):
    fig.text(x, y, s, fontsize=8.5, weight="bold", ha="left", va="center")


def blank(rect):
    ax = fig.add_axes(rect)
    ax.set(xlim=(0, 100), ylim=(0, 60))
    ax.axis("off")
    return ax


def box(ax, x, y, w, h, s, ec=MUTED, fc=PALE, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.8", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", **{"fontsize": 7.5, "linespacing": 1.25, **k})


def arrow(ax, a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=1.1, color=color, shrinkA=0, shrinkB=0))


(lo, hi), (y0, y), target, new = D["allowed"], D["readings"], D["target"], D["next"]["other"]["command"]

# (a) two outcomes
title(0.015, 0.975, "(a) Step 1: a reply is a copy or a rewrite")
a = blank([0.01, 0.53, 0.47, 0.41])
box(a, 1, 21, 27, 18, f"Last reply\n{y} words\n(limit {hi})")
box(a, 37, 22.5, 22, 15, "Request\nnumber $c$", ec=BLUE, fc="#eaf2fc")
arrow(a, (28, 30), (37, 30))
box(a, 72, 38, 27, 18, "Copy\nsame text,\nsame count", ec=ORANGE, fc="#fef0e8")
box(a, 72, 4, 27, 18, "Rewrite\ncount moves\nwith $c$", ec=BLUE, fc="#eaf2fc")
arrow(a, (59, 33), (72, 47), ORANGE)
arrow(a, (59, 27), (72, 13), BLUE)
a.text(60, 45, "chance $p$", ha="right", va="center")
a.text(60, 15, "chance $1-p$", ha="right", va="center")

# (b) fit from random requests
title(0.515, 0.975, "(b) Step 2: fit both from random requests")
b = fig.add_axes([0.585, 0.625, 0.4, 0.305])
F = D["fit"]
for cop, col, mk, lab in ((True, ORANGE, "s", "copy: no move"), (False, BLUE, "o", "rewrite: moves with the request")):
    q = [f for f in F if f["copied"] == cop]
    b.scatter([f["asked"] for f in q], [f["moved"] for f in q], s=11, color=col, marker=mk, lw=0.4, ec="white", label=lab, zorder=3)
b.axhline(0, color="#d5d5d5", lw=0.6, zorder=0)
b.set_xlabel("Change asked for (share of the stated number)", labelpad=2)
b.set_ylabel("Change made", labelpad=2)
b.tick_params(length=2, pad=2)
b.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.0, borderpad=0.1, labelspacing=0.2)
b.set_ylim(min(f["moved"] for f in F) - 0.1, max(f["moved"] for f in F) + 0.65)

# (c) choose
title(0.015, 0.475, "(c) Step 3: pick the likeliest number")
c = fig.add_axes([0.075, 0.105, 0.4, 0.325])
C, p, q = np.array(D["candidates"]), np.array(D["p"]), np.array(D["q"])
h = (1 - p) * q
c.bar(C, h, width=9, color=[GREEN if x == new else "#c4c9d1" for x in C], zorder=2)
c.plot(C, 1 - p, color=ORANGE, marker="s", ms=3.5, lw=1.3, zorder=3)
c.plot(C, q, color=BLUE, marker="o", ms=3.5, lw=1.3, zorder=3)
c.set(ylim=(0, 1.42), xlim=(84, 229), xticks=C, yticks=(0, 0.5, 1))
c.tick_params(length=2, pad=2)
c.set_xlabel("Requested number of words", labelpad=2)
c.set_ylabel("Chance", labelpad=2)
c.text(100, 1.10, "a rewrite lands in range, $q$", color=INK, ha="left")
c.plot([95, 98.5], [1.125, 1.125], color=BLUE, lw=1.5)
c.text(100, 1.22, "the reply is not a copy, $1-p$", color=INK, ha="left")
c.plot([95, 98.5], [1.245, 1.245], color=ORANGE, lw=1.5)
c.text(100, 1.34, "both (bars): the reply lands, $h=(1-p)q$", color=INK, ha="left")
c.add_patch(plt.Rectangle((95, 1.335), 3.5, 0.055, color=GREEN))
c.annotate("same number\nas last time", (target, 1 - p[list(C).index(target)] + 0.02), (target + 17, 0.93), fontsize=7, ha="left", va="center",
           arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": MUTED, "mutation_scale": 7})

# (d) what happened
title(0.515, 0.475, "(d) The next reply in this conversation")
d = blank([0.51, 0.03, 0.48, 0.42])
for y1, num, r, col, fc, res in ((36, target, D["next"]["same"], ORANGE, "#fef0e8", "{} words\nsame text, over the limit"),
                                 (8, new, D["next"]["other"], GREEN, "#e6f5f1", "{} words\nnew text, passes")):
    box(d, 1, y1, 39, 16, ("Restate: " if num == target else "KOMPAS: ") + f"ask for {num}", ec=col, fc="white")
    arrow(d, (40, y1 + 8), (50, y1 + 8), col)
    box(d, 50, y1, 49, 16, res.format(r["y"]), ec=col, fc=fc)
fig.savefig(HERE / "fig_method_example.pdf")
