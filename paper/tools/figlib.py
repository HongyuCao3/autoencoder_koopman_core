"""figlib.py: drawing parts for explainer figures in papers (matplotlib, vector output, data-unit canvas).
Extracted from the ConceptAttentionPlus figures (examples/ConceptAttentionPlus). Copy this file next to your figure script:

    import figlib as F
    F.set_dirs(assets="docs/figure_ideas/assets", out="docs/figure_ideas/figs")
    fig, ax = F.canvas(W=240, H=94, s=0.05)        # 240 x 94 data units, 0.05 in per unit -> 12 x 4.7 in
    F.band(ax, 1, 1, 56, 92); F.T(ax, 3.5, 88.6, "(a) The task", size=11.5, weight="bold", ha="left")
    F.img(ax, "test_image", 4, 63, 17, frame="#59606e"); F.net(ax, 25, 56, 11, 18); F.lock(ax, 31, 53, 0.5)
    F.path(ax, [(21.5, 71), (25, 71)])              # orthogonal connectors: list the corner points
    F.save(fig, "whatwhy")                          # png + svg + pdf

Units: everything is placed in data units on an equal-aspect canvas, so a design is a grid of numbers you can reason
about. Choose s so that (W * s) / printed width gives readable text: printed pt = size * printed_width / (W * s).

Visual vocabulary (keep it across all figures of one paper; see references/visual-vocabulary.md):
  trapezoid + dots = neural network (grey face + lock = frozen)   small-square rectangle = latent / patch features
  column of tinted squares = one vector                            photo = real dataset image (cyan outline = label)
  orange = positive / target side, blue = negative / background side, green = ours / correct, grey = old / baseline
"""
import pathlib
import numpy as np
import PIL.Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyBboxPatch, FancyArrowPatch

A = pathlib.Path("assets"); OUT = pathlib.Path("figs")
INK, MUT, LINE = "#1d2330", "#6b7280", "#c9cdd6"
P_C, N_C, FRZ, CY, OK, BAD = "#d9622b", "#4a7fb5", "#e4e7ee", "#00b8d9", "#2a9d6a", "#c8353b"
OLD = "#8a909c"
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})


def set_dirs(assets=None, out=None):
    """assets: folder of exported panels (<name>.png); out: where save() writes."""
    global A, OUT
    if assets: A = pathlib.Path(assets)
    if out: OUT = pathlib.Path(out); OUT.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ canvas
def canvas(W, H, s, x0=0):
    fig = plt.figure(figsize=((W - x0) * s, H * s)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off"); return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=170 if ext == "png" else None, facecolor="white")
    plt.close(fig)


def T(ax, x, y, s, size=10, color=INK, ha="center", va="center", weight="normal", style="normal", z=10, **k):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style, zorder=z, **k)


# ------------------------------------------------------------------ images
_cache = {}
def load(name):
    if name not in _cache: _cache[name] = np.array(PIL.Image.open(A / f"{name}.png").convert("RGB"))
    return _cache[name]


def img(ax, name, x, y, w, frame=None, lw=2.0, z=2):
    """photo with lower-left corner (x, y), side w."""
    ax.imshow(load(name), extent=(x, x + w, y, y + w), zorder=z, interpolation="bilinear"); ax.set_xlim(*ax.get_xlim())
    if frame: ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=frame, lw=lw, zorder=z + 1))


def stack(ax, names, x, y, w, dx, dy, frame, lw=2.0):
    """overlapping photos, back one first; (x, y) = lower-left of the FRONT photo; the others sit up/right."""
    n = len(names)
    for i, nm in enumerate(names):
        k = n - 1 - i; img(ax, nm, x + k * dx, y + k * dy, w, frame=frame, lw=lw, z=2 + 2 * i)


# ------------------------------------------------------------------ squares: latent / patch features / vectors
def squares(ax, x, y, nx, ny, cs, colors, gap=0.18, ec="none", alpha=None, z=3):
    """nx*ny small squares, cell size cs, (x, y) lower-left; colors[row][col] with row 0 on top."""
    for r in range(ny):
        for c in range(nx):
            a = 1 if alpha is None else alpha[r][c]
            ax.add_patch(Rectangle((x + c * cs + gap / 2, y + (ny - 1 - r) * cs + gap / 2), cs - gap, cs - gap, fc=colors[r][c], ec=ec, lw=0.5, alpha=a, zorder=z))


def latent(ax, x, y, n=5, cs=1.5, depth=3, seed=0, noisy=False):
    """latent = stacked sheets of small squares (channels); `noisy` greys them out a little."""
    rng = np.random.RandomState(seed); d = 0.8
    for k in range(depth - 1, -1, -1):
        base = rng.rand(n, n)
        cols = [[plt.cm.GnBu(0.25 + 0.5 * base[r][c]) if not noisy else tuple(np.array(plt.cm.GnBu(0.25 + 0.5 * base[r][c])) * 0.6 + 0.4 * rng.rand() * np.array([1, 1, 1, 0]) + np.array([0, 0, 0, 0.4])) for c in range(n)] for r in range(n)]
        squares(ax, x + k * d, y + k * d, n, n, cs, cols, ec="white", z=3 + (depth - k) * 0.1)
    return (x, y, n * cs + (depth - 1) * d, n * cs + (depth - 1) * d)


PASTEL = ["#e7b7c8", "#f0cf9e", "#b9d9b0", "#a9cfe3", "#c9b8e3", "#f2e29a", "#9fd3c9", "#e8a9a0"]
def fgrid(ax, x, y, n, cs, seed=0, mask=None, edge=None, z=3):
    """grid of patch features: every square is one vector (random pastel = 'different content').
    mask: bool n*n marks the patches kept for the average, the others fade."""
    rng = np.random.RandomState(seed)
    cols = [[PASTEL[rng.randint(len(PASTEL))] for _ in range(n)] for _ in range(n)]
    al = None if mask is None else [[1.0 if mask[r][c] else 0.28 for c in range(n)] for r in range(n)]
    squares(ax, x, y, n, n, cs, cols, ec="white", alpha=al, z=z)
    if edge and mask is not None:
        for r in range(n):
            for c in range(n):
                if mask[r][c]: ax.add_patch(Rectangle((x + c * cs + .09, y + (n - 1 - r) * cs + .09), cs - .18, cs - .18, fill=False, ec=edge, lw=1.1, zorder=z + 1))
    return n * cs


def vec(ax, x, y, color, n=6, cs=1.7, w=1.7, seed=0):
    """one vector = a column of small squares in tints of `color`."""
    rng = np.random.RandomState(seed)
    base = np.array(matplotlib.colors.to_rgb(color))
    for i in range(n):
        t = 0.55 + 0.45 * rng.rand(); c = tuple(base * t + (1 - t))
        ax.add_patch(Rectangle((x, y + (n - 1 - i) * cs), w, cs - 0.14, fc=c, ec="none", zorder=3))
    return n * cs


def region_mask(name, n):
    """patches (n*n) a generated lesion image's concept word marks: read off the green overlay of *_region.png."""
    a = load(name + "_region").astype(int); b = load(name).astype(int)
    d = (np.abs(a - b).sum(-1) > 60).astype(float)
    k = 224 // n
    return (d[:n * k, :n * k].reshape(n, k, n, k).mean((1, 3)) > 0.5).tolist()


# ------------------------------------------------------------------ neural networks: trapezoid with connected dots
def net(ax, x, y, w, h, cols=(3, 4, 4, 3), grow=0.0, frozen=True, hi=(), dim=(), lw=1.4, r=0.95, z=4, face=None, ec=None, hatch=None):
    """trapezoid whose left/right heights differ by `grow` (>0 opens to the right); dots in columns, adjacent
    columns fully connected. hi = highlighted column indices (orange ring), dim = faded columns.
    Returns dict with left/right edge x and a function giving the edge y-range."""
    cy = y + h / 2; hl, hr = h / 2 * (1 - grow), h / 2 * (1 + grow) if grow > 0 else h / 2
    if grow < 0: hl, hr = h / 2, h / 2 * (1 + grow)
    poly = [(x, cy - hl), (x + w, cy - hr), (x + w, cy + hr), (x, cy + hl)]
    ax.add_patch(Polygon(poly, closed=True, fc=face or (FRZ if frozen else "white"), ec=ec or "#59606e", lw=lw, zorder=z, hatch=hatch, joinstyle="round"))
    n = len(cols); pos = []
    for i, k in enumerate(cols):
        f = (i + 0.5) / n; px = x + f * w; half = hl + (hr - hl) * f
        ys = [cy] if k == 1 else list(np.linspace(cy - half * 0.68, cy + half * 0.68, k))
        pos.append([(px, yy) for yy in ys])
    for i in range(n - 1):
        for a in pos[i]:
            for b in pos[i + 1]:
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#8f96a5", lw=0.45, alpha=0.55 if i + 1 not in dim else 0.2, zorder=z + 0.1)
    for i, col in enumerate(pos):
        for (px, py) in col:
            ax.add_patch(Circle((px, py), r, fc="white", ec=P_C if i in hi else "#59606e", lw=1.6 if i in hi else 0.8, zorder=z + 0.3, alpha=0.4 if i in dim else 1))
    return dict(x0=x, x1=x + w, cy=cy, hl=hl, hr=hr, cols=pos)


def lock(ax, x, y, s=1.0, color="#59606e"):
    """small padlock = frozen / never trained."""
    ax.add_patch(FancyBboxPatch((x - 1.5 * s, y - 1.2 * s), 3 * s, 2.4 * s, boxstyle="round,pad=0,rounding_size=0.4", fc=color, ec="none", zorder=12))
    t = np.linspace(0, np.pi, 20); ax.plot(x + 0.95 * s * np.cos(t), y + 1.2 * s + 1.0 * s * np.sin(t), color=color, lw=1.6 * s, zorder=12)


def cross(ax, cx, cy, d=3.2, color=BAD, lw=3.0, z=20):
    ax.plot([cx - d, cx + d], [cy - d, cy + d], color=color, lw=lw, zorder=z, solid_capstyle="round")
    ax.plot([cx - d, cx + d], [cy + d, cy - d], color=color, lw=lw, zorder=z, solid_capstyle="round")


# ------------------------------------------------------------------ orthogonal connectors
def path(ax, pts, color="#3b4252", lw=1.5, head=True, ls="-", z=6, ms=11):
    xs, ys = zip(*pts)
    if head:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=z))
    else:
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")


def badge(ax, x, y, s, r=2.6, fc=INK, size=11):
    ax.add_patch(Circle((x, y), r, fc=fc, ec="none", zorder=12)); T(ax, x, y - 0.05, s, size=size, color="white", weight="bold", z=13)


def chip(ax, x, y, w, h, s, color, size=8.5, fc=None, tc=None, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc or "white", ec=color, lw=1.4, zorder=5))
    T(ax, x + w / 2, y + h / 2, s, size=size, color=tc or color, weight="bold" if bold else "normal")


def band(ax, x, y, w, h, color="#f4f5f8", ec=LINE, lw=1.0, rs=2.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rs}", fc=color, ec=ec, lw=lw, zorder=0.5))


def mark(ax, x, y, ok, size=13):
    """green check for the new / correct side, red cross for the old / wrong side of a contrast."""
    T(ax, x, y, "✓" if ok else "✗", size=size, color=OK if ok else BAD, weight="bold", z=30)
