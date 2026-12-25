#!/usr/bin/env python3
"""Figures of the report from docs/report/data/ -> docs/report/figures/: python3 docs/report/figures.py"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "axes.titlesize": 11, "axes.titlelocation": "left", "figure.dpi": 100, "savefig.dpi": 200})
# colour and line style follow the method: FT3D black dashed, thesis method orange, FRESH now blue
FT = dict(color=INK, ls=(0, (4, 2)), label="FT3D")
OLD = dict(color=ORANGE, label="Thesis method")
NEW = dict(color=BLUE, label="FRESH now")


def csv(name):
    return np.genfromtxt(f"{HERE}/data/{name}.csv", delimiter=",", names=True)


def have(name):
    return os.path.exists(f"{HERE}/data/{name}.csv")


def smooth(t, y, w=2e-3):
    """Mean over 2 ms: the logged velocity is a difference over 20 steps."""
    n = max(1, int(round(w / (t[2] - t[1])))) | 1
    k = np.ones(n)
    return np.convolve(y, k, "same") / np.convolve(np.ones_like(y), k, "same")


def save(fig, name):
    fig.savefig(f"{HERE}/figures/{name}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def speed():
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot([40, 80], [304, 2904], "o-", color=ORANGE, ms=8, label="CPU code, 24 threads")
    ax.plot([40, 80, 96, 128, 192], [13.8, 19.3, 20.7, 37.6, 117], "o-", color=BLUE, ms=8, label="GPU code, RTX 5080")
    ax.set(xscale="log", yscale="log", xlabel="Cells per direction", ylabel="Time per step [ms]", ylim=(8, 6000))
    ax.set_xticks([40, 80, 96, 128, 192], ["40", "80", "96", "128", "192"]); ax.minorticks_off()
    ax.set_yticks([10, 100, 1000], ["10", "100", "1,000"])
    for n, a, b in ((40, 304, 13.8), (80, 2904, 19.3)):
        ax.annotate("", (n, b * 1.25), (n, a / 1.25), arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
        ax.text(n * 1.03, (a * b) ** 0.5, f"{a / b:.0f}x faster", color=INK, va="center")
    ax.legend(loc="upper right"); save(fig, "speed")


def histories(case, old, new, name, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    f = csv(f"ft3d_{case}")
    for d, st in ((csv(old), OLD), (csv(new), NEW), (f, FT)):
        y = d["uz"] if st is FT else smooth(d["t"], d["uz"])
        ax[0].plot(1e3 * d["t"], y, **st); ax[1].plot(1e3 * d["t"], d["E"], **st)
    ax[0].set(ylabel="Rise velocity [m/s]", xlabel="Time [ms]", ylim=(0, None), xlim=(0, 200))
    ax[1].set(ylabel="Height / width", xlabel="Time [ms]", ylim=(0, 1.02), xlim=(0, 200))
    ax[0].legend(loc="lower right"); fig.tight_layout(); save(fig, name)


def sensitivity():
    """2 mm: does the answer change with more harmonics or a finer grid?"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7)); f = csv("ft3d_i200")
    for run, lab, c in (("i200_fixed", "100³, ℓmax 10", BLUE), ("i200_n100_l14", "100³, ℓmax 14", AQUA), ("i200_n100_l20", "100³, ℓmax 20", YELLOW), ("i200_n150_l10", "150³, ℓmax 10", "#8a4fd0")):
        if have(run):
            d = csv(run); ax[0].plot(1e3 * d["t"], smooth(d["t"], d["uz"]), color=c, label=lab); ax[1].plot(1e3 * d["t"], d["E"], color=c)
    for a, k in zip(ax, ("uz", "E")): a.plot(1e3 * f["t"], f[k], **{**FT, "label": "FT3D, 100³"}); a.set(xlabel="Time [ms]", xlim=(0, 200))
    g = csv("ft3d_i200_n150")
    for a, k in zip(ax, ("uz", "E")): a.plot(1e3 * g["t"], g[k], color="#8a4fd0", ls=(0, (4, 2)), label="FT3D, 150³")
    ax[0].set(ylabel="Rise velocity [m/s]", ylim=(0.2, 0.36)); ax[1].set(ylabel="Height / width", ylim=(0.4, 1.0))
    ax[0].legend(loc="lower right"); fig.tight_layout(); save(fig, "sensitivity_2mm")


def stability():
    """4 mm: height / width of every run; a cross marks where a run became unstable."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True); f = csv("ft3d_i400")
    new = (("i400_fixed", "100³, ℓmax 10", BLUE), ("i400_n100_l14", "100³, ℓmax 14", AQUA), ("i400_n100_l20", "100³, ℓmax 20", YELLOW), ("i400_n100_l28", "100³, ℓmax 28", "#d6336c"), ("i400_n150_l10", "150³, ℓmax 10", "#8a4fd0"))
    old = (("i400_thesis", "100³, ℓmax 10", BLUE), ("i400_thesis_l20", "100³, ℓmax 20", YELLOW), ("i400_thesis_n150", "150³, ℓmax 10", "#8a4fd0"))
    for a, runs, title in ((ax[0], old, "Thesis method"), (ax[1], new, "FRESH now (x: run became unstable)")):
        for run, lab, c in runs:
            d = csv(run)
            if run in UNSTABLE:  # stop at the first jump: what follows is no longer a bubble
                jump = np.flatnonzero(abs(np.diff(d["E"])) > 0.02); d = d[:jump[0] + 1] if len(jump) else d
            a.plot(1e3 * d["t"], d["E"], color=c, label=lab)
            if run in UNSTABLE: a.plot(1e3 * d["t"][-1], d["E"][-1], "x", color=c, ms=11, mew=3, zorder=5)
        a.plot(1e3 * f["t"], f["E"], **{**FT, "label": "FT3D, 100³"}); a.set(xlabel="Time [ms]", xlim=(0, 120), ylim=(0.2, 1.02), title=title); a.legend(loc="upper right", fontsize=9)
    ax[0].set_ylabel("Height / width"); fig.tight_layout(); save(fig, "stability_4mm")


UNSTABLE = ("i400_n100_l20", "i400_n100_l28", "i400_n150_l10")


def shapes(old2, new2, old4, new4):
    fig, ax = plt.subplots(2, 4, figsize=(10, 4.2), sharex=True, sharey=True)
    for i, (o, n, lab) in enumerate(((old2, new2, "2 mm"), (old4, new4, "4 mm"))):
        a, b = csv(o + "_shape"), csv(n + "_shape")
        for j, t in enumerate(("0.02", "0.04", "0.08", "0.2")):
            k = t.replace(".", "")
            ref = csv("ft3d_i400_shape") if i else None
            for d, st in ((a, OLD), (b, NEW)) + (((ref, FT),) if i else ()):
                if f"x_{k}" in d.dtype.names: ax[i, j].plot(d[f"x_{k}"], d[f"z_{k}"], **st)
            ax[i, j].set_aspect("equal"); ax[i, j].set_title(f"{lab}, {float(t) * 1e3:.0f} ms")
            ax[i, j].set_xlim(-1.9, 1.9); ax[i, j].set_ylim(-1.15, 1.15)
    for x in ax[1]: x.set_xlabel("x / R")
    for x in ax[:, 0]: x.set_ylabel("z / R")
    h, l = ax[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02)); fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, "shapes")


def lamb():
    d = csv("lamb_fixed"); w = np.sqrt(24 * 10 / (300 + 0.2)); tau = 1 / (5 * 0.35e-2)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(d["t"], 0.025 * np.exp(-d["t"] / tau) * np.cos(w * d["t"]), color=INK, ls=(0, (4, 2)), label="Lamb's theory", zorder=3)
    ax.plot(d["t"], d["c20"], color=BLUE, label="FRESH")
    ax.set(xlabel="Time [-]", ylabel="Amplitude of mode 2 / R", xlim=(0, 10), ylim=(-0.03, 0.036))
    ax.legend(loc="upper right", ncol=2); save(fig, "lamb")


def sketch():
    """Velocity across the interface in one direction. Illustration, not data."""
    fig, ax = plt.subplots(figsize=(7.4, 3.5)); ax.grid(False)
    x = np.linspace(-3, 3, 200); xi = 0.0
    u = np.where(x > xi, 0.62 - 0.07 * x, 0.62 - 0.55 * x / 2.2)
    ax.axvspan(-3, xi, color=GRID, alpha=0.6, lw=0); ax.axvline(xi, color=INK2, lw=1.2)
    ax.plot(x, u, color=ORANGE, label="Velocity (kink at the interface)")
    xe = np.array([-2.0, 0.5]); ax.plot([-1.75, 0.0], 0.62 - 0.07 * np.array([-1.75, 0.0]), color=BLUE, ls=(0, (3, 2)), label="Liquid velocity, extended into the gas")
    f = np.arange(-2.5, 3, 1.0)
    ax.plot(f[f < 0], 0.62 - 0.25 * f[f < 0], "o", color=ORANGE, ms=8, mec="white", mew=1.5)
    ax.plot(f[f > 0], 0.62 - 0.07 * f[f > 0], "o", color=BLUE, ms=8, mec="white", mew=1.5)
    g = f[(f < 0) & (f > -2)]; ax.plot(g, 0.62 - 0.07 * g, "o", color="white", mec=BLUE, mew=2, ms=8)
    ax.text(-2.9, 0.33, "Gas", color=INK2); ax.text(2.55, 0.33, "Liquid", color=INK2); ax.text(0.06, 0.33, "Interface", color=INK2)
    ax.annotate("Used by the thesis method", (-0.5, 0.745), (-0.25, 1.12), arrowprops=dict(arrowstyle="->", color=INK2), color=INK)
    ax.annotate("Used now", (-0.5, 0.64), (-1.35, 0.46), arrowprops=dict(arrowstyle="->", color=INK2), color=INK)
    ax.set(xlim=(-3, 3), ylim=(0.28, 1.45), xlabel="Distance from the interface, in cells", ylabel="Tangential velocity"); ax.set_yticks([])
    ax.legend(loc="upper right"); save(fig, "extension")


if __name__ == "__main__":
    speed(); lamb(); sketch()
    histories("i200", "i200_l10", "i200_fixed", "bubble_2mm", "2 mm")
    sensitivity(); stability()
    if have("i400_thesis"):
        histories("i400", "i400_thesis", "i400_fixed", "bubble_4mm", "4 mm"); shapes("i200_l10", "i200_fixed", "i400_thesis", "i400_fixed")
