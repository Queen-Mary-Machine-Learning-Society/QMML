"""Plot helpers for Session 1 (k-means and e-means).

Nothing here is part of the lesson: it only draws pictures, so that the notebook
can stay focused on the algorithms.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------------------------------------------------------------- style
NAVY, PANEL = "#0b1f3f", "#0f2449"
TEXT, MUTED, GRID = "#e8efff", "#9db3dc", "#24406f"
CYAN = "#6fdcff"                                          # "look here"
COLORS = ["#22a7d8", "#e8742c", "#8f63f0", "#d0559a"]     # one per cluster
MARKERS = ["o", "s", "^", "D"]


def use_style():
    plt.rcParams.update({
        "figure.facecolor": NAVY, "savefig.facecolor": NAVY, "axes.facecolor": PANEL,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
        "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "legend.frameon": False, "legend.labelcolor": TEXT,
        "figure.dpi": 110, "lines.linewidth": 2,
    })


def bare(ax):
    """Remove ticks and grid: for scatter plots where only the shape matters."""
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- clusters
def points(ax, X, labels=None, size=22, alpha=0.8):
    if labels is None:
        ax.scatter(*X.T, s=size, c=MUTED, alpha=alpha, linewidths=0)
    else:
        for j in np.unique(labels):
            m = labels == j
            ax.scatter(*X[m].T, s=size, c=COLORS[j % 4], marker=MARKERS[j % 4], alpha=alpha, linewidths=0)
    bare(ax)


def centres(ax, C, size=230, color=None, marker=None):
    for j, c in enumerate(C):
        ax.scatter(*c, s=size, c=color or COLORS[j % 4], marker=marker or MARKERS[j % 4],
                   edgecolors="white", linewidths=2.2, zorder=5)


def spokes(ax, X, C, labels):
    """A line from every point to its centre: k-means minimises their squared lengths."""
    for j in range(len(C)):
        for p in X[labels == j]:
            ax.plot([p[0], C[j, 0]], [p[1], C[j, 1]], color=COLORS[j % 4], lw=0.7, alpha=0.45, zorder=1)


def moves(ax, C_old, C_new):
    for a, b in zip(C_old, C_new):
        if np.linalg.norm(b - a) > 1e-3:
            ax.annotate("", xy=b, xytext=a, zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color="white", lw=1.8, shrinkA=0, shrinkB=7))


def regions(ax, C, X, pad=0.06):
    """Shade the part of the plane that belongs to each centre."""
    lo, hi = X.min(0), X.max(0)
    lo, hi = lo - pad * (hi - lo), hi + pad * (hi - lo)
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    G = np.c_[xx.ravel(), yy.ravel()]
    near = ((G[:, None] - C[None]) ** 2).sum(2).argmin(1).reshape(xx.shape)
    ax.contourf(xx, yy, near, levels=np.arange(len(C) + 1) - 0.5, colors=COLORS[:len(C)], alpha=0.14, zorder=0)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))


def step_by_step(X, history, show=None):
    """One panel per entry of `history`, a list of (centres, labels, loss)."""
    show = show or range(len(history))
    fig, axes = plt.subplots(1, len(show), figsize=(3.1 * len(show), 3.3))
    for ax, t in zip(np.atleast_1d(axes), show):
        C, labels, loss = history[t]
        regions(ax, C, X)
        points(ax, X, labels, size=12)
        if t > 0:
            moves(ax, history[t - 1][0], C)
        centres(ax, C, size=150)
        ax.set_title(f"pass {t}   loss {loss:.2f}" if t else f"start   loss {loss:.2f}", fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- photo
def photo_row(photos, titles, width=4.2):
    fig, axes = plt.subplots(1, len(photos), figsize=(width * len(photos), width * 0.75))
    for ax, im, t in zip(np.atleast_1d(axes), photos, titles):
        ax.imshow(np.clip(im, 0, 1), interpolation="nearest")
        ax.set_title(t)
        bare(ax)
    fig.tight_layout()
    return fig


def palette(ax, C):
    """The centres of a colour clustering, drawn as swatches sorted by brightness."""
    C = np.clip(C[np.argsort(C.sum(1))], 0, 1)
    ax.imshow(C[None], aspect="auto", interpolation="nearest")
    bare(ax)


# ---------------------------------------------------------------- race animation
def race(X, lloyd_frames, emeans_frames, path, fps=8):
    """Two algorithms on the same data and the same clock.

    Each list holds (passes_over_the_data, centres, loss) tuples. The frame shown
    at time t is the last state reached after reading t passes' worth of points.
    """
    clock = [f[0] for f in emeans_frames]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9), dpi=100)
    rng = np.random.default_rng(0)
    shown = X[rng.choice(len(X), min(5000, len(X)), replace=False)]
    dots, titles = [], []
    for ax in axes:
        ax.scatter(*shown.T, s=2, c=MUTED, alpha=0.35, linewidths=0)
        bare(ax)
        dots.append(ax.scatter([], [], s=34, c=CYAN, edgecolors=NAVY, linewidths=0.8, zorder=5))
        titles.append(ax.set_title(""))
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    def draw(i):
        t = clock[min(i, len(clock) - 1)]
        for name, frames, d, title in zip(("k-means", "e-means"), (lloyd_frames, emeans_frames), dots, titles):
            passes, C, loss = [f for f in frames if f[0] <= t + 1e-9][-1]
            d.set_offsets(C)
            title.set_text(f"{name}   {t:.1f} passes   loss {loss:.4f}")
        return dots

    FuncAnimation(fig, draw, frames=len(clock) + 2 * fps, blit=False).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
