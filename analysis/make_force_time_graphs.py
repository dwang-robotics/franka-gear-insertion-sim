"""Forces on each gear over time, from the penetration-test runs (gear_results/penetration/<case>_<gear>/*_forces.csv).

Run from C:\\IsaacLab:  uv run python gear_results/make_force_time_graphs.py [case]
case defaults to light_ke40000 (100 g small gear, stiff gear contact). Writes gear_results/penetration/force_time/<case>_<gear>.png
Each figure: push along the shaft, sideways, up-down (by what is pushing), and how deep the fingers overlap the gear.
Edit titles in TITLES / PANELS below.
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "penetration")
OUT = os.path.join(SRC, "force_time")
os.makedirs(OUT, exist_ok=True)
CASE = sys.argv[1] if len(sys.argv) > 1 else "light_ke40000"
GEARS = {"gear20": "small gear", "gear40": "medium gear", "gear60": "large gear"}
PHASES = ["approach", "descend", "close", "lift", "carry", "insert", "release", "retract", "final"]

# ---- editable text ----
TITLES = {n: f"Forces on the {g} over time" for n, g in GEARS.items()}
SUBTITLE = "What pushes on the gear at each moment. Shaded bands are the steps of the move."
PANELS = [("along", "Along the shaft (N)", "+ = pushing the gear back off the shaft"),
          ("side", "Sideways (N)", "across the shaft"),
          ("vert", "Up-down (N)", "+ = up"),
          ("pen", "Fingers sunk into gear (mm)", "")]
# -----------------------

# who is pushing: (label, colour, source names in the log)
SOURCES = [("fingers", "#2a78d6", ["fingerL", "fingerR"]),
           ("shaft", "#eb6834", ["shaft"]),
           ("back plate", "#1baf7a", ["plate"]),
           ("other (wall, floor, arm)", "#8a8984", ["wall", "ground", "robot", "gear"])]
INK, INK2, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#f0efec"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5,
    "legend.frameon": False, "lines.linewidth": 1.6,
})


def load(path):
    with open(path) as f:
        cols = f.readline().strip().split(",")
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return {c: d[:, i] for i, c in enumerate(cols)}


def force(d, n, names, axis):
    return sum(d.get(f"{n}_{s}_{k}{axis}", 0) for s in names for k in "NF")


def figure(n):
    full = glob.glob(os.path.join(HERE, CASE, "*_forces.csv"))  # a full three-gear run folder (e.g. smooth/both_kd800)
    path = full or glob.glob(os.path.join(SRC, f"{CASE}_{n}", "*_forces.csv"))
    if not path:
        print("missing", CASE, n)
        return
    d = load(path[0])
    ph = d["phase"].astype(int)
    keep = (ph <= 7) & ((d["gear"] == list(GEARS).index(n)) if full else True)  # this gear's part; drop the idle tail
    d = {k: v[keep] for k, v in d.items()}
    t, ph = d["t"] - d["t"][0], d["phase"].astype(int)
    keep = np.ones(len(t), bool)
    fig, axes = plt.subplots(4, 1, figsize=(11, 9.5), sharex=True, gridspec_kw={"hspace": 0.32})
    fig.text(0.06, 0.965, TITLES[n], fontsize=14, fontweight="bold", color=INK)
    fig.text(0.06, 0.94, SUBTITLE, fontsize=10.5, color=INK2)
    # step bands
    edges = np.flatnonzero(np.diff(ph[keep])) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, keep.sum() - 1]
    for ax, (key, ylabel, note) in zip(axes, PANELS):
        for i, (a, b) in enumerate(zip(starts, ends)):
            if i % 2:
                ax.axvspan(t[a], t[b], color=BAND, zorder=0, lw=0)
        if key == "pen":
            ax.plot(t[keep], 1000 * d[f"{n}_pen_fingers"][keep], color=SOURCES[0][1], label="fingers")
        else:
            axis = {"along": "x", "side": "y", "vert": "z"}[key]
            sign = -1 if key == "along" else 1
            for label, col, names in SOURCES:
                y = sign * force(d, n, names, axis)
                if np.ndim(y) and np.abs(y[keep]).max() > 0.5:
                    ax.plot(t[keep], y[keep], color=col, label=label)
            ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel(ylabel)
        if note:
            ax.text(1.0, 1.02, note, transform=ax.transAxes, ha="right", fontsize=9, color=INK2)
    # step names on top panel
    top = axes[0]
    for a, b in zip(starts, ends):
        if t[b] - t[a] > 0.4:
            top.text((t[a] + t[b]) / 2, 1.13, PHASES[ph[keep][a]], transform=top.get_xaxis_transform(),
                     ha="center", fontsize=9, color=INK2)
    handles = {}
    for ax in axes[:3]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [s[0] for s in SOURCES if s[0] in handles]
    fig.legend([handles[l] for l in order], order, loc="lower center", ncol=len(order), bbox_to_anchor=(0.5, 0.005))
    axes[-1].set_xlabel("seconds")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.09)
    out = os.path.join(OUT, f"{CASE.replace('/', '_').replace(chr(92), '_')}_{n}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("wrote", out)


for n in GEARS:
    figure(n)
