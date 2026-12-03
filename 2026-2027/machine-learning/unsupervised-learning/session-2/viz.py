"""Plot helpers for Session 2 (PCA).

Nothing here is part of the lesson: it only draws pictures. Colours mean the same
thing everywhere: cyan = the direction u, orange = the shadow we keep, pink = what we lose.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

NAVY, PANEL = "#0b1f3f", "#0f2449"
TEXT, MUTED, GRID = "#e8efff", "#9db3dc", "#24406f"
CYAN = "#6fdcff"                                          # the direction u
COLORS = ["#22a7d8", "#e8742c", "#8f63f0", "#d0559a"]
KEEP, LOSE = COLORS[1], COLORS[3]                         # shadow (kept), residual (lost)
MARKERS = ["o", "s", "^", "D"]
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#4a3596", "#9a72f2", "#f1eaff"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#e8742c", "#33436b", "#22a7d8"])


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


def direction(degrees):
    """The unit vector that points `degrees` above the horizontal."""
    a = np.radians(degrees)
    return np.array([np.cos(a), np.sin(a)])


def plane(ax, lim, ylim=None, bare=True):
    ylim = ylim or lim
    ax.set(xlim=(-lim, lim), ylim=(-ylim, ylim), aspect="equal")
    if bare:
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(False)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)


def points(ax, X, size=26, color=MUTED, alpha=0.85, marker="o"):
    ax.scatter(X[:, 0], X[:, 1], s=size, c=color, alpha=alpha, marker=marker, linewidths=0, zorder=3)


def classes(ax, X, y, size=20, alpha=0.8):
    for c in np.unique(y):
        points(ax, X[y == c], size=size, color=COLORS[int(c) % 4], alpha=alpha, marker=MARKERS[int(c) % 4])


def line(ax, u, length=20, color=CYAN, lw=1.2, alpha=0.6):
    ax.plot([-length * u[0], length * u[0]], [-length * u[1], length * u[1]], color=color, lw=lw, alpha=alpha, zorder=1)


def arrow(ax, v, color=CYAN, lw=2.8, start=(0, 0)):
    ax.annotate("", xy=np.add(start, v), xytext=start, zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=16))


def shadows(ax, X, u, residuals=True, size=20):
    """Drop every point straight down onto the line through u."""
    P = np.outer(X @ u, u)
    if residuals:
        for a, b in zip(X, P):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=LOSE, lw=0.9, alpha=0.6, zorder=2)
    ax.scatter(P[:, 0], P[:, 1], s=size, c=KEEP, linewidths=0, zorder=4)


def ellipse(ax, S, radius=1.0, **style):
    """The curve of points whose distance from the middle is `radius` standard deviations."""
    values, vectors = np.linalg.eigh(S)
    t = np.linspace(0, 2 * np.pi, 200)
    E = radius * (np.c_[np.cos(t), np.sin(t)] * np.sqrt(values)) @ vectors.T
    ax.plot(E[:, 0], E[:, 1], **{**dict(color=MUTED, lw=1.4), **style})


def digits_row(images, titles=None, size=1.15):
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size * 1.25))
    for i, (ax, im) in enumerate(zip(axes, images)):
        if np.min(im) < -0.01 and np.max(np.abs(im)) <= 1:          # a direction: blue is plus, orange is minus
            m = np.abs(im).max()
            look = dict(cmap=DIVERGING, vmin=-m, vmax=m)
        else:                                                       # an image: ink from 0 to 16
            look = dict(cmap="gray", vmin=0, vmax=16)
        ax.imshow(np.reshape(im, (8, 8)), interpolation="nearest", **look)
        ax.axis("off")
        if titles:
            ax.set_title(titles[i], fontsize=9, loc="center")
    fig.tight_layout(pad=0.3)
    return fig


def stretch(ax, S, u, title, lim=4.4, ylim=3.2):
    """White: the direction u. Blue (or cyan, if it did not turn): where S sends it."""
    plane(ax, lim, ylim)
    v = S @ u
    same = abs(u[0] * v[1] - u[1] * v[0]) < 1e-6 * np.linalg.norm(v)
    if same:
        line(ax, u)
    arrow(ax, v, color=CYAN if same else COLORS[0], lw=3)
    arrow(ax, u, color=TEXT, lw=2)
    ax.set_title(title, fontsize=10)


def rotating_line(X, path, fps=15, frames=90, lim=4.6):
    """Turn the line through half a circle and draw the variance of the shadows as it turns."""
    angles = np.linspace(0, 180, frames, endpoint=False)
    variance = [(X @ direction(a)).var(ddof=1) for a in angles]
    top = angles[int(np.argmax(variance))]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.8), dpi=100, gridspec_kw=dict(width_ratios=[1.1, 1]))

    def draw(i):
        for ax in (a1, a2):
            ax.clear()
        u = direction(angles[i])
        plane(a1, lim)
        points(a1, X)
        line(a1, u)
        shadows(a1, X, u)
        arrow(a1, 2 * u)
        a1.set_title("Every point and its shadow")
        a2.plot(angles, variance, color=GRID, lw=2)
        a2.plot(angles[:i + 1], variance[:i + 1], color=KEEP)
        a2.plot(angles[i], variance[i], "o", ms=10, color=KEEP)
        a2.axvline(top, color=CYAN, lw=1, ls="--")
        a2.set(xlim=(0, 180), ylim=(0, 1.12 * max(variance)), xticks=range(0, 181, 45), xlabel="direction of the line (degrees)",
               title=f"Variance of the shadows: {variance[i]:.1f}")
        fig.tight_layout()

    FuncAnimation(fig, draw, frames=frames).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
