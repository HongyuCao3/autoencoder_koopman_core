#!/usr/bin/env python3
"""Explainer figures: fig_whatwhy (Introduction: what, why) and fig_method (Section 3: how).

    python3 tools/fig_explainer.py [whatwhy] [method]

Every number is made up for illustration (a request for 80 to 100 words); no experimental data enters. The relations
follow the method: a first correction usually rewrites, a repeated number usually brings a copy, and a rewrite moves
part of the way toward the request. One unit is 0.05 in and the canvas is 6.5 in wide, so font sizes are printed ones.
Colors (palette.py): orange = copy, purple = rewrite, green = in range / KOMPAS, grey = restating.
"""
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # this figlib, not the skill's copy
import figlib as F
import palette as P
from figlib import INK, MUT, band, lock, mark, net, path, plt

PAPER = pathlib.Path(__file__).resolve().parents[1]
plt.rcParams["mathtext.fontset"] = "cm"
COPY, REW, OK, OLD = P.ORANGE, P.REGALIA, P.BOWMAN, P.ROCK
LCOPY, LREW, LOK = P.ORANGE_T, P.REGALIA_T, P.BOWMAN_T
TEXT = {COPY: P.BRICK, OLD: P.MUTED}  # darker inks where the fill color is too light for text
S = 6.6  # body text, printed pt


def T(ax, x, y, s, color=INK, **k):
    return F.T(ax, x, y, s, color=TEXT.get(color, color), **k)


def chip(ax, x, y, w, h, s, color, **k):
    F.chip(ax, x, y, w, h, s, color, tc=TEXT.get(color, color), **k)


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


X, W = (0.5, 44.0, 87.5), 42  # three panels of equal width, shared by both figures


def width(ax, s, size, weight="normal"):
    """Printed width of a string in data units, for centering a group of marks."""
    t = ax.text(0, 0, s, fontsize=size, fontweight=weight)
    b = t.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
    t.remove()
    return b.width


def head(ax, x, y, s, n=None):
    """Panel title centered on x, with a numbered badge if n is given."""
    w = width(ax, s, 7.8, "bold")
    if n:
        F.badge(ax, x - w / 2 - 0.6, y, str(n), r=1.6, size=7.2)
        x += 1.9
    T(ax, x, y, s, size=7.8, weight="bold")


def verdict(ax, x, y, ok, s, color=INK):
    """Check or cross followed by a word, centered on x as one group."""
    w = width(ax, s, S)
    mark(ax, x - w / 2 - 0.4, y, ok, 7.5)
    T(ax, x + 1.2, y, s, size=S, color=color)


def whatwhy():
    fig, ax = F.canvas(130, 43, 0.05)
    TITLE, SUB, ASK, DOC, END = 39.4, 35.2, 31, 21.4, 3
    for x in X:
        band(ax, x, 0.5, W, 42)

    # (a) what: a loop, mirrored about the panel's middle
    m = X[0] + W / 2
    head(ax, m, TITLE, "(a) What: steer a count")
    chip(ax, m - 17.5, 31, 35, 4.6, "“Summarize in 80–100 words.”", INK, size=S)
    l, r, mid, low = m - 13.5, m + 13.5, 23.6, 11.4
    net(ax, l - 4, mid - 4, 8, 8, r=0.5)
    doc(ax, r - 2.6, mid - 3.3, h=6.6, seed=1)
    path(ax, [(l, 31), (l, mid + 4)], ms=8)
    path(ax, [(l + 4, mid), (r - 2.6, mid)], ms=8)
    path(ax, [(r, mid - 3.3), (r, low), (m + 11.5, low)], ms=8)
    path(ax, [(m - 11.5, low), (l, low), (l, mid - 4)], color=OK, ms=8)
    ax.add_patch(FancyBboxPatch((m - 11.5, low - 3.2), 23, 6.4, boxstyle="round,pad=0,rounding_size=1", fc=LOK, ec=OK, lw=1.3, zorder=4))
    T(ax, m, low, "controller: which\nnumber to ask for?", size=S, color=OK, weight="bold", linespacing=1.15)
    T(ax, m + 0.7, mid + 1.7, "reply", size=S, color=MUT)
    T(ax, l + 4.9, mid - 4, "language\nmodel", size=S, color=MUT, ha="left", linespacing=1.1)
    T(ax, r - 3.5, mid - 4, "130\nwords", size=S, weight="bold", ha="right", linespacing=1.1)
    verdict(ax, m - 10, END, False, "weights, logits")
    verdict(ax, m + 10, END, False, "over $T$ replies")

    # (b), (c): the same rows and one count axis
    def Y(c):
        return 5.6 + (c - 66) * 11.4 / 54

    def axis(x):
        ax.add_patch(Rectangle((x + 1.2, Y(80)), W - 2.4, Y(100) - Y(80), fc=P.BAND_T, ec="none", zorder=1))

    def column(x, a, seed, col, fc):
        """One request and the reply under it."""
        chip(ax, x - 2.8, ASK - 1.8, 5.6, 3.6, a, col, size=S, fc=fc, bold=True)
        path(ax, [(x, ASK - 1.8), (x, DOC + 5.7)], ms=6, lw=1.0)
        doc(ax, x - 2.6, DOC, h=5.6, seed=seed, ec=col, fc=fc)

    def point(x, c, col, side=False):
        ax.add_patch(Circle((x, Y(c)), 0.85, fc=col, ec="white", lw=0.6, zorder=7))
        T(ax, x + (1.7 if side else 0), Y(c) + (0 if side else 2.1), str(c), size=S, color=col, weight="bold", ha="left" if side else "center")

    m = X[1] + W / 2
    head(ax, m, TITLE, "(b) Why: a repeat brings a copy")
    axis(X[1])
    T(ax, m - 10.5, Y(90), "80–100 words", size=S, color=OK)
    ax.plot([m, m], [1.8, 36.6], color=P.STADIUM, lw=0.8, ls=(0, (3, 2)), zorder=2)
    for c0, second, col, fc, name, ok, end in ((m - 10.5, ("90", 115, 2), COPY, LCOPY, "restate the goal", False, "same text"),
                                               (m + 10.5, ("70", 94, 3), OK, LOK, "change the number", True, "new text")):
        T(ax, c0, SUB, name, size=S, color=MUT)
        a, b = c0 - 4.6, c0 + 4.6
        column(a, "90", 2, INK, "white")
        column(b, second[0], second[2], col, fc)
        ax.plot([a, b], [Y(115), Y(second[1])], color=OLD if not ok else OK, lw=1.3, zorder=3)
        point(a, 115, INK)
        point(b, second[1], col)
        T(ax, c0, DOC + 2.8, "≠" if ok else "=", size=9, color=col, weight="bold")
        verdict(ax, c0, END, ok, end, col)

    m = X[2] + W / 2
    head(ax, m, TITLE, "(c) Why: how far matters")
    T(ax, m, SUB, "after a reply of 115 words", size=S, color=MUT)
    axis(X[2])
    T(ax, m - 13.5, Y(90), "80–100", size=S, color=OK)
    ax.plot([X[2] + 1.2, X[2] + W - 1.2], [Y(115)] * 2, color=MUT, lw=0.8, ls=(0, (3, 2)), zorder=2)
    for x, a, c, sd, col, fc, s, ok in ((m - 13.5, "90", 115, 2, COPY, LCOPY, "copied", False), (m, "70", 94, 3, OK, LOK, "lands", True),
                                        (m + 13.5, "40", 72, 5, REW, LREW, "too far", False)):
        column(x, a, sd, col, fc)
        if c != 115:
            path(ax, [(x, Y(115)), (x, Y(c) + 0.6)], color=col, ms=7, lw=1.4)
        point(x, c, col, side=c != 115)
        verdict(ax, x, END, ok, s, col)
    save(fig, "fig_whatwhy")


def step(ax, x, y, s, n=None, w=11.2, h=5.4, fc=LOK, tc=P.BOWMAN_D, ec=OK):
    """A node of the workflow centered on (x, y), with its step number on the top edge."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fc, ec=ec, lw=1.4, zorder=5))
    T(ax, x, y - (0.3 if n else 0), s, size=7, weight="bold", color=tc)
    if n:
        F.badge(ax, x, y + h / 2, str(n), r=1.35, size=6.4)


def die(ax, x, y, w=4):
    ax.add_patch(FancyBboxPatch((x, y), w, w, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec=INK, lw=1.0, zorder=5))
    for a, b in ((0.25, 0.25), (0.75, 0.75), (0.5, 0.5), (0.25, 0.75), (0.75, 0.25)):
        ax.add_patch(Circle((x + a * w, y + b * w), 0.085 * w, fc=INK, ec="none", zorder=6))


def method():
    fig, ax = F.canvas(130, 59.5, 0.05)
    # workflow: seven evenly spaced nodes on one line, inputs and the loop on the line below
    band(ax, 0.5, 43.5, 129, 15.5)
    M, LOW, TOP = 52, 45.2, 57.2
    N = [9.5 + 18.5 * i for i in range(7)]
    HALF = (5.6, 5.6, 5.6, 3.8, 2.6, 5.6, 5.6)
    for y in ((44.4, 50.8), (55.4, 58.1)):  # broken where the fitted parts pass from one lane to the other
        ax.plot([(N[1] + N[2]) / 2] * 2, y, color=P.STADIUM, lw=0.9, ls=(0, (3, 2)))
    T(ax, (N[0] + N[1]) / 2, TOP, "once, before use", size=S, color=MUT, style="italic")
    T(ax, N[4], TOP, "every turn", size=S, color=MUT, style="italic")
    for i in range(6):
        path(ax, [(N[i] + HALF[i], M), (N[i + 1] - HALF[i + 1], M)], color=OK if i == 5 else INK, ms=8)
    for i, s, size in ((1, r"$p,\,f,\,\varepsilon$", 7.4), (2, r"$c_{t+1}$", 7.8), (5, "yes", S)):
        T(ax, (N[i] + HALF[i] + N[i + 1] - HALF[i + 1]) / 2, M + 1.9, s, size=size, color=OK if i == 5 else INK)
    for i, s in enumerate(("model", "fit", "choose")):
        step(ax, N[i], M, s, i + 1)
    net(ax, N[3] - 3.8, M - 3.1, 7.6, 6.2, r=0.4)
    T(ax, N[3], 47.8, "language model", size=5.8, color=MUT)
    doc(ax, N[4] - 2.6, M - 2.8, h=5.6, seed=3)
    T(ax, N[4], 47.8, "reply", size=5.8, color=MUT)
    step(ax, N[5], M, "in range?", fc="white", tc=INK, ec=INK)
    step(ax, N[6], M, "deliver", fc=OK, tc="white")
    g = width(ax, "random $c$", S)
    die(ax, N[1] - g / 2 - 2.2, LOW - 1.3, 2.6)
    T(ax, N[1] + 1.4, LOW, "random $c$", size=S, color=MUT)
    path(ax, [(N[1], LOW + 1.1), (N[1], M - 2.7)], ms=7)
    s, c = r"no: update the state $x_t$", (N[2] + N[5]) / 2
    g = width(ax, s, S) / 2 + 0.8
    path(ax, [(N[5], M - 2.7), (N[5], LOW), (c + g, LOW)], head=False)
    path(ax, [(c - g, LOW), (N[2], LOW), (N[2], M - 2.7)], ms=8)
    T(ax, c, LOW, s, size=S)

    TITLE, FORK, BOX, H = 38.7, 26.9, 2, 20.2
    for x in X:
        band(ax, x, 0.5, W, 42)

    def branches(m, left, right):
        """Two mirrored boxes under one source: orange on the left, purple on the right."""
        for c0, edge, col, fc, s in ((m - 10.2, -6.8, COPY, LCOPY, left), (m + 10.2, 6.8, REW, LREW, right)):
            path(ax, [(m + edge, FORK), (c0, FORK), (c0, BOX + H)], color=col, ms=8)
            ax.add_patch(FancyBboxPatch((c0 - 9.4, BOX), 18.8, H, boxstyle="round,pad=0,rounding_size=1", fc=fc, ec=col, lw=1.2, zorder=3))
            T(ax, c0, BOX + H - 2, s, size=7, color=col, weight="bold")
        return m - 10.2, m + 10.2

    # 1 model
    m = X[0] + W / 2
    head(ax, m, TITLE, "Copy or rewrite", 1)
    for i, (sym, s) in enumerate(((r"$y_t$", "last count"), (r"$y_{t-1}$", "one before"), (r"$c_t$", "last asked"), (r"$m_t$", "copied?"))):
        x = m - 19.6 + 9.8 * i
        ax.add_patch(Rectangle((x, 30.8), 9.8, 5.4, fc="white", ec=P.ROCK, lw=0.8, zorder=3))
        T(ax, x + 4.9, 34.5, sym, size=7.5)
        T(ax, x + 4.9, 32.1, s, size=5.8, color=MUT)
    path(ax, [(m, 30.8), (m, FORK + 1.9)], ms=6)
    a, b = branches(m, "copy", "rewrite")
    chip(ax, m - 6.8, FORK - 1.9, 13.6, 3.8, r"request $c$", OK, size=S, fc=LOK, bold=True)
    for x, col, sd, ch, s, eq in ((a, COPY, 2, "chance $p$", "count stays", r"$y_{t+1}=y_t$"), (b, REW, 3, "chance $1-p$", "count moves with $c$", r"$y_{t+1}=f(x_t,c)+\varepsilon$")):
        T(ax, x, BOX + H - 4.6, ch, size=S)
        doc(ax, x - 2.6, BOX + 7.4, h=6, seed=sd, ec=col)
        T(ax, x, BOX + 5.1, s, size=5.8, color=MUT)
        T(ax, x, BOX + 2.2, eq, size=7.5)

    # 2 fit
    m = X[1] + W / 2
    head(ax, m, TITLE, "Fit from random requests", 2)
    g = width(ax, "draw $c$ at random", S)
    die(ax, m - g / 2 - 2.7, 32, 3.2)
    T(ax, m + 1.6, 33.6, "draw $c$ at random", size=S)
    path(ax, [(m, 32), (m, FORK + 2.7)], ms=6)
    for dx, sd, col, fc in ((-4.7, 2, REW, LREW), (0, 2, COPY, LCOPY), (4.7, 3, REW, LREW)):
        doc(ax, m + dx - 2.1, FORK - 2.7, w=4.2, h=5.4, seed=sd, ec=col, fc=fc, lw=0.9)
    a, b = branches(m, "all replies", "rewrites only")
    for x, s, eq in ((a, "change in request", "copy chance $p(x,c)$"), (b, "request $c$", r"count $f(x,c)$, noise $\varepsilon$")):
        ax.add_patch(Rectangle((x - 7.8, BOX + 6.3), 15.6, 10, fc="white", ec=P.STADIUM, lw=0.8, zorder=4))
        T(ax, x, BOX + 4.9, s, size=5.6, color=MUT)
        T(ax, x, BOX + 2.2, eq, size=6)
    t = np.linspace(-1, 1, 50)
    ax.plot(a + 6.6 * t, BOX + 7.7 + 7.2 / (1 + np.exp(5 * t)), color=COPY, lw=1.8, zorder=5)
    fx, fy = (lambda v: b + 6.6 * v), (lambda v: BOX + 11.3 + 3.3 * v)
    ax.plot(fx(t), fy(t), color=REW, lw=1.8, zorder=5)
    for v, d in ((-0.8, 1.4), (-0.48, -1.4), (-0.16, 1.4), (0.16, -1.4), (0.48, 1.4), (0.8, -1.4)):
        ax.plot([fx(v)] * 2, [fy(v), fy(v) + d], color=P.REGALIA_M, lw=0.9, zorder=5)
        ax.add_patch(Circle((fx(v), fy(v) + d), 0.48, fc=REW, ec="none", zorder=6))

    # 3 choose
    m = X[2] + W / 2
    head(ax, m, TITLE, "Ask what is likely to land", 3)
    C = (50, 70, 90, 110, 130)
    xs = [m + 7.6 * (i - 2) for i in range(5)]
    np_, q = np.array([.8, .75, .2, .65, .7]), np.array([.35, .9, .3, .12, .06])
    for x, c in zip(xs, C):
        chosen = c == 70
        F.chip(ax, x - 2.9, 32.6, 5.8, 3.5, str(c), OK if chosen else P.STADIUM, size=S, fc=LOK if chosen else "white", tc=OK if chosen else MUT, bold=chosen)
    for y0, v, col, pale, s in ((23.4, np_, COPY, P.ORANGE_M, "not a copy, $1-p$"), (14.4, q, REW, P.REGALIA_M, "×  rewrite lands, $q$"),
                                (5.4, np_ * q, OK, P.REFLECTION, "=  reply lands, $h$")):
        T(ax, m, y0 + 6.7, s, size=S, color=col)
        ax.plot([xs[0] - 3.4, xs[-1] + 3.4], [y0] * 2, color=P.ROCK, lw=0.8, zorder=3)
        for x, h, c in zip(xs, v, C):
            ax.add_patch(Rectangle((x - 2, y0), 4, 5.4 * h, fc=col if c == 70 else pale, ec="none", zorder=4))
    T(ax, xs[2], 26.4, "just\nasked", size=5.6, color=MUT, linespacing=1.0)
    T(ax, m, 3, "send 70, read, choose again", size=S, color=OK, weight="bold")
    save(fig, "fig_method")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("whatwhy", "method"):
        {"whatwhy": whatwhy, "method": method}[name]()
