"""Zoomed force-time graphs of the first grasp and of seating, comparing runs in gear_results/grasp/.

Run from C:\\IsaacLab:  uv run python gear_results/make_grasp_graphs.py
Writes gear_results/grasp/graphs/grasp_<gear>.png and seat_<gear>.png. Edit titles in the TEXT block.
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(HERE, "grasp")
OUT = os.path.join(SRC, "graphs")
os.makedirs(OUT, exist_ok=True)
P = json.load(open(os.path.join(ROOT, "gear_assets", "x2_light", "params.json")))
GEARS = {"gear20": "small gear", "gear40": "medium gear", "gear60": "large gear"}

# ---- editable text ----
GRASP_TITLE = "First grasp up close: the {g}"
GRASP_SUB = "The moment the fingers close on the gear, at three finger closing speeds."
SEAT_TITLE = "Seating up close: the {g}"
SEAT_SUB = "The last moment of sliding on, as the gear meets the back plate."
# runs compared on each graph: (folder, legend label, colour); same run = same colour on every graph
GRASP_RUNS = [("base", "fingers snap shut (~0.8 m/s)", "#0b2f5e"),
              ("close100", "close at 100 mm/s", "#3987e5"),
              ("close50", "close at 50 mm/s", "#a9cdf6")]
SEAT_RUNS = [("base", "as before (20 N min. grip)", "#0b2f5e"),
             ("drive8", "lighter grip on small gear (8 N min.)", "#eb6834"),
             ("close50_drive8_seat", "lighter grip + aim from gear in hand", "#1baf7a")]
# -----------------------
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5,
    "legend.frameon": False, "lines.linewidth": 1.8,
})


def load(p):
    c = open(p).readline().strip().split(",")
    d = np.loadtxt(p, delimiter=",", skiprows=1)
    return {k: d[:, i] for i, k in enumerate(c)}


_cache = {}


def run(name):
    if name not in _cache:
        r = os.path.join(SRC, name)
        main = [p for p in glob.glob(os.path.join(r, "*.csv")) if not p.endswith("_forces.csv")]
        fl = glob.glob(os.path.join(r, "*_forces.csv"))
        _cache[name] = (load(main[0]), load(fl[0])) if main and fl else None
    return _cache[name]


def header(fig, title, sub):
    fig.text(0.07, 0.965, title, fontsize=14, fontweight="bold", color=INK)
    fig.text(0.07, 0.935, sub, fontsize=10.5, color=INK2)


def grasp(n):
    i = list(GEARS).index(n)
    rb = P["gears"][n]["r_boss"] * 1000
    fig, ax = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True, gridspec_kw={"hspace": 0.3})
    header(fig, GRASP_TITLE.format(g=GEARS[n]), GRASP_SUB)
    for name, label, col in GRASP_RUNS:
        r = run(name)
        if r is None:
            continue
        d, f = r
        t0 = d["t"][np.flatnonzero((d["gear"] == i) & (d["phase"] == 2))[0]]
        w = (d["t"] >= t0 - 0.05) & (d["t"] <= t0 + 0.8)
        wf = (f["t"] >= t0 - 0.05) & (f["t"] <= t0 + 0.8) & (f["gear"] == i)
        ms, msf = 1000 * (d["t"][w] - t0), 1000 * (f["t"][wf] - t0)
        ax[0].plot(ms, 1000 * d["finger_q"][w], color=col, label=label)
        ax[1].plot(ms, d[n + "_NL"][w] + d[n + "_NR"][w], color=col)
        ax[2].plot(msf, 1000 * f[n + "_pen_fingers"][wf], color=col, marker="o", ms=2.5)
        ax[3].plot(ms, d[n + "_fL_z"][w] + d[n + "_fR_z"][w], color=col)
    ax[0].axhline(rb, color=INK2, lw=1, ls="--")
    ax[0].text(800, rb, "gear surface ", ha="right", va="bottom", fontsize=9, color=INK2)
    ax[3].axhline(P["gears"][n]["mass"] * 9.81, color=INK2, lw=1, ls="--")
    ax[3].text(800, P["gears"][n]["mass"] * 9.81, "gear weight ", ha="right", va="bottom", fontsize=9, color=INK2)
    for a, lab in zip(ax, ["Finger position (mm\nfrom centre)", "Squeeze, both\nfingers (N)",
                           "Fingers sunk\ninto gear (mm)", "Fingers lifting\nthe gear (N)"]):
        a.set_ylabel(lab)
    ax[-1].set_xlabel("milliseconds after the fingers start closing")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.9, bottom=0.1)
    fig.savefig(os.path.join(OUT, f"grasp_{n}.png"), dpi=130)
    plt.close(fig)


def seat(n):
    i = list(GEARS).index(n)
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True, gridspec_kw={"hspace": 0.3})
    header(fig, SEAT_TITLE.format(g=GEARS[n]), SEAT_SUB)
    for name, label, col in SEAT_RUNS:
        r = run(name)
        if r is None:
            continue
        d = r[0]
        s = (d["gear"] == i) & ((d["phase"] == 5) | (d["phase"] == 6))
        push = -(d[n + "_net_x"] - d[n + "_fL_x"] - d[n + "_fR_x"])
        k = np.flatnonzero(s & (push > 0.5))
        if not len(k):
            continue
        t0 = d["t"][k[0]]
        w = s & (d["t"] >= t0 - 0.2) & (d["t"] <= t0 + 1.0)
        ms = 1000 * (d["t"][w] - t0)
        rel = 1000 * (d[n + "_x"] - d["tcp_x"])
        ax[0].plot(ms, push[w], color=col, label=label)
        slip = np.where(d["phase"][w] == 5, rel[w][0] - rel[w], np.nan)  # + = gear pushed back toward the palm; only while gripped
        ax[1].plot(ms, slip, color=col)
        ax[2].plot(ms, d[n + "_NL"][w] + d[n + "_NR"][w], color=col)
    for a, lab in zip(ax, ["Plate pushing\ngear back (N)", "Gear slipping\nback in hand (mm)", "Squeeze, both\nfingers (N)"]):
        a.set_ylabel(lab)
    ax[-1].set_xlabel("milliseconds after the gear touches the plate (each line drops to 0 when the fingers let go)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.88, bottom=0.12)
    fig.savefig(os.path.join(OUT, f"seat_{n}.png"), dpi=130)
    plt.close(fig)


for n in GEARS:
    grasp(n)
    seat(n)
    print("wrote", n)
