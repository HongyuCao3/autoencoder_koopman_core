#!/usr/bin/env python3
"""Explainer figures: fig_whatwhy (Introduction: what, why) and fig_method (Section 3: how).

    python3 tools/fig_explainer.py [whatwhy] [method]

Every number is made up for illustration (a request for 80 to 100 words); no experimental data enters. The relations
follow the method: a first correction usually rewrites, a repeated number usually brings a copy, and a rewrite moves
part of the way toward the request. One unit is 0.05 in and the canvas is 6.5 in wide, so font sizes are printed ones.
Colors: orange = copy, blue = rewrite, green = in range / KOMPAS, grey = restating.
"""
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

import figlib as F
from figlib import INK, MUT, T, band, chip, lock, mark, net, path, plt

PAPER = pathlib.Path(__file__).resolve().parents[1]
plt.rcParams["mathtext.fontset"] = "cm"
COPY, REW, OK, OLD = "#d9622b", "#2f74b5", "#1f8a5b", "#7b818d"
LCOPY, LREW, LOK = "#fdf0e9", "#eaf2fa", "#e6f4ec"
S = 6.6  # body text, printed pt


def save(fig, name):
    """The PDF goes to the paper, the PNG to the Chinese translation."""
    fig.savefig(PAPER / "figs" / f"{name}.pdf", facecolor="white")
    fig.savefig(PAPER.parent / "docs/article/译稿/figures" / f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)


def doc(ax, x, y, w=5.2, h=6.6, seed=0, ec=INK, fc="white", lw=1.0):
    """A reply: a page whose line lengths depend on `seed`, so equal seeds are visibly the same text."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.5", fc=fc, ec=ec, lw=lw, zorder=4))
    r = np.random.RandomState(seed)
    for i in range(5):
        ax.plot([x + 0.8, x + 0.8 + (w - 1.6) * (0.4 + 0.6 * r.rand())], [y + h * (5 - i) / 6] * 2, color=ec, lw=1.0, zorder=5,
                solid_capstyle="butt")


def head(ax, x, y, s, n=None):
    if n:
        F.badge(ax, x + 1.6, y, str(n), r=1.7, size=7.5)
        x += 4.4
    T(ax, x, y, s, size=7.8, weight="bold", ha="left")


def whatwhy():
    fig, ax = F.canvas(130, 43, 0.05)
    for x, w in ((0.5, 36), (38, 52), (91.5, 38)):
        band(ax, x, 0.5, w, 42)
    # rows shared by the panels
    TITLE, SUB, ASK, DOC, END = 39.6, 35.6, 31.4, 21.9, 2.8

    # (a) what
    head(ax, 2, TITLE, "(a) What: steer a count")
    chip(ax, 2.5, 30.6, 32, 4.4, "“Summarize in 80–100 words.”", INK, size=S)
    net(ax, 6, 19.4, 9, 8.4, r=0.5)
    lock(ax, 16.8, 20.2, 0.4)
    T(ax, 12.2, 17.4, "language model", size=S, color=MUT)
    path(ax, [(10.5, 30.6), (10.5, 28.1)], ms=7)
    doc(ax, 21.8, 20.8, h=5.6, seed=1)
    path(ax, [(15, 23.6), (21.8, 23.6)], ms=8)
    T(ax, 24.4, 28.2, "reply", size=S, color=MUT)
    T(ax, 27.8, 23.6, "130\nwords", size=S, ha="left", weight="bold")
    ax.add_patch(FancyBboxPatch((8, 8.9), 25, 6.2, boxstyle="round,pad=0,rounding_size=1", fc=LOK, ec=OK, lw=1.3, zorder=4))
    T(ax, 20.5, 12, "controller: which\nnumber to ask for?", size=S, color=OK, weight="bold", linespacing=1.1)
    path(ax, [(24.4, 20.8), (24.4, 15.1)], ms=8)
    path(ax, [(8, 12), (3, 12), (3, 23.6), (6.2, 23.6)], color=OK, ms=8)
    for y, s in ((6.2, "no weights, no logits"), (END, "no more than $T$ replies")):
        mark(ax, 4.5, y, False, 7.5)
        T(ax, 6.8, y, s, size=S, ha="left")

    # (b), (c): one count axis for both panels
    def Y(c):
        return 4.6 + (c - 60) * 12.2 / 70

    def axis(x0, x1):
        ax.add_patch(Rectangle((x0, Y(80)), x1 - x0, Y(100) - Y(80), fc="#cfeadb", ec="none", zorder=1))

    def column(x, a, seed, col, fc):
        """One request and the reply under it."""
        if a:
            chip(ax, x - 2.6, ASK - 1.7, 5.2, 3.4, a, col, size=S, fc=fc, bold=True)
            path(ax, [(x, ASK - 1.7), (x, DOC + 5.7)], ms=5, lw=1.0)
        else:
            T(ax, x, ASK, "first", size=S, color=MUT)
        doc(ax, x - 2.6, DOC, h=5.6, seed=seed, ec=col, fc=fc)

    head(ax, 39.5, TITLE, "(b) Why: a repeat brings a copy")
    for y, s, col in ((ASK, "ask", MUT), (DOC + 2.8, "reply", MUT), (Y(115), "count", MUT), (Y(90), "80–100", OK)):
        T(ax, 39.5, y, s, size=S, color=col, ha="left")
    axis(47.5, 88.8)
    ax.plot([68.15, 68.15], [1.8, 37], color="#c9cdd6", lw=0.8, ls=(0, (3, 2)))
    for xs, asks, cnt, seeds, col, name, ok, end in (
            ((50.7, 57.7, 64.7), (None, "90", "90"), (130, 115, 115), (1, 2, 2), OLD, "restate", False, "same text, no move"),
            ((71.6, 78.6, 85.6), (None, "90", "70"), (130, 115, 94), (1, 2, 3), OK, "change", True, "new text, lands")):
        T(ax, xs[1] - 1, SUB, name, size=7, color=col, weight="bold")
        mark(ax, xs[1] + 5, SUB, ok, 8)
        ax.plot(xs, [Y(c) for c in cnt], color=col, lw=1.3, zorder=3)
        for i, (x, a, c, sd) in enumerate(zip(xs, asks, cnt, seeds)):
            dc, fc = ((OK, LOK) if ok else (COPY, LCOPY)) if i == 2 else (INK, "white")
            column(x, a, sd, dc, fc)
            ax.add_patch(Circle((x, Y(c)), 0.8, fc=dc, ec="white", lw=0.6, zorder=6))
            T(ax, x, Y(c) + 2.1, str(c), size=S, color=dc, weight="bold")
        T(ax, xs[1], END, end, size=S, color=OK if ok else COPY)
    ax.add_patch(Circle((61.2, 20.1), 1.15, fc="white", ec=COPY, lw=0.9, zorder=8))
    T(ax, 61.2, 20.05, "=", size=7, color=COPY, weight="bold")
    for x, e in ((57.7, 60.05), (64.7, 62.35)):
        path(ax, [(x, DOC), (x, 20.1), (e, 20.1)], color=COPY, lw=0.9, head=False)

    head(ax, 93, TITLE, "(c) Why: how far matters")
    T(ax, 110.5, SUB, "after the reply of 115 words", size=S, color=MUT)
    axis(93, 128)
    ax.plot([93, 128], [Y(115)] * 2, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    for x, a, c, sd, col, fc, s, ok in ((99, "90", 115, 2, COPY, LCOPY, "copied", False), (110.5, "70", 94, 3, OK, LOK, "lands", True),
                                        (122, "40", 72, 5, REW, LREW, "overshoots", False)):
        column(x, a, sd, col, fc)
        mark(ax, x + 4.4, ASK, ok, 7.5)
        if c != 115:
            path(ax, [(x, Y(115)), (x, Y(c) + 0.6)], color=col, ms=7, lw=1.4)
        ax.add_patch(Circle((x, Y(c)), 0.8, fc=col, ec="white", lw=0.6, zorder=7))
        if c == 115:
            T(ax, x, Y(c) + 2.1, str(c), size=S, color=col, weight="bold")
        else:
            T(ax, x + 1.6, Y(c), str(c), size=S, color=col, weight="bold", ha="left")
        T(ax, x, END, s, size=S, color=col)
    save(fig, "fig_whatwhy")


def step(ax, x, y, w, h, s, n):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=LOK, ec=OK, lw=1.4, zorder=5))
    T(ax, x + w / 2, y + h / 2, s, size=7.2, weight="bold", color="#14593b")
    F.badge(ax, x + w, y + h, str(n), r=1.5, size=6.8)


def die(ax, x, y, w=4):
    ax.add_patch(FancyBboxPatch((x, y), w, w, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec=INK, lw=1.0, zorder=5))
    for a, b in ((0.25, 0.25), (0.75, 0.75), (0.5, 0.5), (0.25, 0.75), (0.75, 0.25)):
        ax.add_patch(Circle((x + a * w, y + b * w), 0.085 * w, fc=INK, ec="none", zorder=6))


def method():
    fig, ax = F.canvas(130, 58.5, 0.05)
    # workflow: everything on one center line, the loop below it
    band(ax, 0.5, 43.5, 129, 14.5, color="#f7f8fa")
    M, LOOP, TOP = 50.8, 46.2, 56
    ax.plot([55.5, 55.5], [44.6, 57], color="#c9cdd6", lw=0.9, ls=(0, (3, 2)))
    T(ax, 2.5, TOP, "once, before use", size=S, color=MUT, ha="left", style="italic")
    T(ax, 57.5, TOP, "every turn", size=S, color=MUT, ha="left", style="italic")
    step(ax, 3, M - 2.7, 13, 5.4, "model", 1)
    path(ax, [(16, M), (30, M)], ms=8)
    T(ax, 23.2, M + 1.8, "operator", size=S)
    step(ax, 30, M - 2.7, 13, 5.4, "fit", 2)
    die(ax, 13, LOOP - 1.4, 2.8)
    T(ax, 16.8, LOOP, "random requests", size=S, ha="left", color=MUT)
    path(ax, [(33.9, LOOP), (36.5, LOOP), (36.5, M - 2.7)], ms=8)
    path(ax, [(43, M), (59, M)], ms=8)
    T(ax, 49.6, M + 1.9, r"$p,\ f,\ \varepsilon$", size=8)
    step(ax, 59, M - 2.7, 13, 5.4, "choose", 3)
    path(ax, [(72, M), (82, M)], ms=8)
    T(ax, 77.3, M + 1.9, r"$c_{t+1}$", size=8)
    net(ax, 82, M - 3.5, 8, 7, r=0.42)
    lock(ax, 91.6, M - 2.7, 0.36)
    T(ax, 86, TOP, "language model", size=S, color=MUT)
    path(ax, [(90, M), (95, M)], ms=8)
    doc(ax, 95, M - 2.8, h=5.6, seed=3)
    path(ax, [(100.2, M), (104.5, M)], ms=8)
    chip(ax, 104.5, M - 2.3, 12, 4.6, "in range?", INK, size=S)
    path(ax, [(116.5, M), (121, M)], color=OK, ms=8)
    T(ax, 118.4, M + 1.8, "yes", size=S, color=OK)
    T(ax, 121.3, M, "deliver", size=S, color=OK, ha="left", weight="bold")
    path(ax, [(110.5, M - 2.3), (110.5, LOOP), (65.5, LOOP), (65.5, M - 2.7)], ms=8)
    T(ax, 111.4, LOOP + 0.8, "no", size=S, ha="left")
    T(ax, 88, LOOP - 1.3, r"state $x_t$: counts and requests so far", size=5.8, color=MUT)

    # three cards of equal width; titles, content tops and end lines share their heights
    X = (0.5, 44, 87.5)
    TITLE, UP, LOW, END = 38.7, 35.6, 5.6, 3
    for x in X:
        band(ax, x, 0.5, 42, 41.5)
    # 1 model
    head(ax, X[0] + 1.3, TITLE, "Copy or rewrite", 1)
    T(ax, 10.3, 34.6, r"state $x_t$", size=S, color=MUT)
    for i, (sym, s) in enumerate(((r"$y_t$", "last count"), (r"$y_{t-1}$", "one before"), (r"$c_t$", "last request"), (r"$m_t$", "was a copy?"))):
        y = 28.6 - i * 4.5
        ax.add_patch(Rectangle((2, y), 16.6, 4.1, fc="white", ec="#9aa1ae", lw=0.8, zorder=3))
        T(ax, 4.6, y + 2, sym, size=7.5)
        T(ax, 7.4, y + 2, s, size=5.8, color=MUT, ha="left")
    chip(ax, 2, 7.6, 16.6, 4.1, r"request $c$", OK, size=S, fc=LOK, bold=True)
    path(ax, [(18.6, 23.9), (21, 23.9)], head=False)
    path(ax, [(18.6, 9.65), (21, 9.65)], head=False)
    path(ax, [(21, 23.9), (21, 28.4), (24.2, 28.4)], color=COPY, ms=8)
    path(ax, [(21, 9.65), (24.2, 9.65)], color=REW, ms=8)
    ax.plot([21, 21], [9.65, 23.9], color="#3b4252", lw=1.5, zorder=7)
    for y, col, fc, a, b, eq, sd in ((20.6, COPY, LCOPY, "copy", "chance $p$", r"$y_{t+1}=y_t$", 2),
                                     (2, REW, LREW, "rewrite", "chance $1-p$", r"$f(x_t,c)+\varepsilon$", 3)):
        ax.add_patch(FancyBboxPatch((24.2, y), 17, 15.6, boxstyle="round,pad=0,rounding_size=1", fc=fc, ec=col, lw=1.2, zorder=3))
        T(ax, 32.7, y + 13.7, a, size=7, color=col, weight="bold")
        T(ax, 32.7, y + 11.3, b, size=S)
        doc(ax, 25, y + 3.9, w=4.6, h=5.6, seed=sd, ec=col)
        T(ax, 35.4, y + 6.9, "same text,\nsame count" if sd == 2 else "count moves\nwith $c$", size=5.6, linespacing=1.1)
        T(ax, 32.7, y + 1.9, eq, size=7.8)

    # 2 fit
    head(ax, X[1] + 1.3, TITLE, "Fit from random requests", 2)
    L, R = 45.5, 65.75  # two plots of width 18.75
    die(ax, L, 31.1, 3.6)
    T(ax, L + 4.6, 32.9, "draw $c$", size=S, ha="left")
    path(ax, [(58, 32.9), (R, 32.9)], ms=8)
    for k, sd in enumerate((2, 2, 6, 3)):
        doc(ax, R + k * 4.85, 30.1, w=4.2, h=5.6, seed=sd, ec=COPY if k == 1 else REW, fc=LCOPY if k == 1 else LREW, lw=0.9)
    path(ax, [(R + 2.1, 30.1), (R + 2.1, 28.4), (L + 9.4, 28.4), (L + 9.4, 26.4)], color=COPY, ms=7)
    path(ax, [(R + 9.4, 30.1), (R + 9.4, 26.4)], color=REW, ms=7)
    for x, col, a, b, s in ((L, COPY, "all replies", "change in request", "copy chance $p(x,c)$"),
                            (R, REW, "rewrites only", "request $c$", "count $f(x,c)$, noise $\\varepsilon$")):
        T(ax, x + 9.4, 25, a, size=S, color=col, weight="bold")
        ax.add_patch(Rectangle((x, 8), 18.75, 15.4, fc="white", ec="#c9cdd6", lw=0.8, zorder=2))
        T(ax, x + 9.4, 6.3, b, size=5.8, color=MUT)
        T(ax, x + 9.4, END, s, size=S, color=col)
    t = np.linspace(-1, 1, 50)
    ax.plot(L + 9.4 + 7.8 * t, 10 + 10.6 / (1 + np.exp(5 * t)), color=COPY, lw=1.8, zorder=4)
    T(ax, L + 13.4, 21.4, "copied?", size=5.8, color=MUT)
    fx, fy = (lambda a: R + 9.4 + 7.8 * a), (lambda a: 15.7 + 5.4 * a)
    ax.plot(fx(t), fy(t), color=REW, lw=1.8, zorder=4)
    for a, d in ((-0.85, 1.6), (-0.55, -1.7), (-0.25, 1.9), (0.1, -1.5), (0.4, 1.4), (0.75, -1.8)):
        ax.plot([fx(a)] * 2, [fy(a), fy(a) + d], color="#9dbbd9", lw=0.9, zorder=3)
        ax.add_patch(Circle((fx(a), fy(a) + d), 0.5, fc=REW, ec="none", zorder=5))

    # 3 choose
    head(ax, X[2] + 1.3, TITLE, "Ask what is likely to land", 3)
    C = (50, 70, 90, 110, 130)
    xs = [106.3 + 5 * i for i in range(5)]
    np_, q = np.array([.8, .75, .2, .65, .7]), np.array([.35, .9, .3, .12, .06])
    T(ax, 89, 34.2, "ask for", size=S, ha="left", color=MUT)
    ax.add_patch(FancyBboxPatch((xs[1] - 2.3, 5), 4.6, 31, boxstyle="round,pad=0,rounding_size=0.8", fc=LOK, ec=OK, lw=1.2, zorder=1))
    for x, c in zip(xs, C):
        T(ax, x, 34.2, str(c), size=S, weight="bold", color=OK if c == 70 else INK)
    for y0, v, col, s in ((25, np_, COPY, "not a copy\n$1-p$"), (15.5, q, REW, "rewrite lands\n$q$"), (6, np_ * q, OK, "reply lands\n$h=(1-p)\\,q$")):
        T(ax, 89, y0 + 3.5, s, size=S, ha="left", color=col)
        ax.plot([xs[0] - 2.3, xs[-1] + 2.3], [y0] * 2, color="#9aa1ae", lw=0.8, zorder=3)
        for x, h, c in zip(xs, v, C):
            ax.add_patch(Rectangle((x - 1.4, y0), 2.8, 7.4 * h, fc=col if col != OK or c == 70 else "#b9bec8", ec="none", zorder=4))
    T(ax, xs[2], 29.3, "just\nasked", size=5.8, color=MUT, linespacing=1.0)
    for y, s in ((23.5, "×"), (14, "=")):
        T(ax, 90.3, y, s, size=9, weight="bold", color=MUT)
    T(ax, X[2] + 21, END, "send 70, read, choose again", size=S, color=OK, weight="bold")
    save(fig, "fig_method")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("whatwhy", "method"):
        {"whatwhy": whatwhy, "method": method}[name]()
