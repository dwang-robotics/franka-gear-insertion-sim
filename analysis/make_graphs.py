"""Gear-insertion graphs for the double-size gears: one point per graph, plain wording.

Run from C:\\IsaacLab:  uv run python gear_results/make_graphs.py
Reads gear_results/x2_gears_euler_ke2500_kd100_dt2ms.csv (no simulation); writes gear_results/graphs/*.png
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

import graph_titles  # gear_results/graph_titles.py: titles come from graph_titles.ini

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(HERE, "x2_gears_euler_ke2500_kd100_dt2ms.csv")
PARAMS = os.path.join(ROOT, "gear_assets", "x2", "params.json")
OUT = os.path.join(HERE, "graphs")
os.makedirs(OUT, exist_ok=True)
for old in glob.glob(os.path.join(OUT, "*.png")):
    os.remove(old)

G = 9.81
ORDER = ["gear20", "gear40", "gear60"]
NAME = {"gear20": "small gear", "gear40": "medium gear", "gear60": "large gear"}
GC = {"gear20": "#2a78d6", "gear40": "#eb6834", "gear60": "#1baf7a"}  # one colour per gear, everywhere
INK, INK2, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#f0efec"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 1.8,
})


def load():
    with open(CSV) as f:
        cols = f.readline().strip().split(",")
    d = np.loadtxt(CSV, delimiter=",", skiprows=1)
    return {c: d[:, i] for i, c in enumerate(cols)}, json.load(open(PARAMS))


def phase_t(d, n, ph):
    """Times of the rows where gear n is being handled in phase ph
    (0 approach, 1 descend, 2 close, 3 lift, 4 carry, 5 insert, 6 release, 7 retract, 8 final)."""
    return d["t"][(d["gear"] == ORDER.index(n)) & (d["phase"] == ph)]


def tilt_deg(d, n):
    """Angle between the gear's axis and the shaft axis (-x): 90 = lying flat, 0 = lined up."""
    ax = Rotation.from_rotvec(np.c_[d[f"{n}_rx"], d[f"{n}_ry"], d[f"{n}_rz"]]).apply([0, 0, 1])
    return np.degrees(np.arccos(np.clip(-ax[:, 0], -1, 1)))


def final_metrics(d, P):
    """Per gear (same definitions as the run's own report): gap to the plate [mm], off-centre [mm] and
    tilt [deg] over the last 1 s, and the biggest shaft force while sliding on [N]."""
    face = P["wall_x"] - P["plate_t"]
    w = d["t"] >= d["t"][-1] - 1.0
    out = {}
    for n in ORDER:
        g = P["gears"][n]
        dy = (d[f"{n}_y"][w].mean() - g["shaft_y"]) * 1000
        dz = (d[f"{n}_z"][w].mean() - P["plate_z"]) * 1000
        fix = np.stack([d[f"{n}_net_{a}"] - d[f"{n}_fL_{a}"] - d[f"{n}_fR_{a}"] for a in "xyz"], axis=1)
        slide = (d["gear"] == ORDER.index(n)) & (d["phase"] == 5) & (face - d[f"{n}_x"] > 0.001)
        out[n] = dict(gap=(face - d[f"{n}_x"][w].mean()) * 1000, off=np.hypot(dy, dz), tilt=tilt_deg(d, n)[w][-1],
                      slide=np.linalg.norm(fix[slide], axis=1).max() if slide.any() else 0.0)
    return out


def title(fig, main, sub):
    head, _, rest = main.partition(". ")
    main = rest if head.isdigit() else main  # no graph numbers in titles; file names set the order
    fig._titles = (fig.suptitle(main, x=0.01, y=1.0, ha="left", va="bottom", fontsize=13, fontweight="bold", color=INK),
                   fig.text(0.01, 0.995, sub, ha="left", va="top", fontsize=10, color=INK2), main, sub)


def save(fig, name):
    if hasattr(fig, "_titles"):  # titles are editable in graph_titles.ini
        t, s, main, sub = fig._titles
        main, sub = graph_titles.apply(name, main, sub)
        t.set_text(main)
        s.set_text(sub)
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def gear_legend(ax, loc="lower right"):
    for n in ORDER:
        ax.plot([], [], color=GC[n], label=NAME[n])
    ax.legend(loc=loc, fontsize=9)


# 1 ---------------------------------------------------------------- grip carries the weight
def g_grip(d, P):
    fig, ax = plt.subplots(figsize=(9, 4))
    for n in ORDER:
        mg = P["gears"][n]["mass"] * G
        t0, t1 = phase_t(d, n, 3)[0], phase_t(d, n, 4)[-1]  # lifted ... end of carry
        w = (d["t"] >= t0) & (d["t"] <= t1)
        ax.plot(d["t"][w] - t0, (d[f"{n}_fL_z"][w] + d[f"{n}_fR_z"][w]) / mg, color=GC[n])
        end = t1 - t0
    ax.axvspan(end - 1.0, end, color=BAND, lw=0, zorder=0)
    ax.text(end - 0.5, 1.75, "measured\nhere", ha="center", va="top", fontsize=9, color=INK2)
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.text(5.0, 0.88, "1.0 = exactly the gear's weight", fontsize=9, color=INK2)
    ax.set_xlabel("seconds since lift-off")
    ax.set_ylabel("finger force ÷ gear weight")
    ax.set_ylim(0, 1.8)
    gear_legend(ax)
    title(fig, "1. The fingers hold up exactly the gear's weight",
          "The spike at 2.5 s is the jolt when the arm starts turning the gear toward the shaft\n")
    fig.tight_layout()
    save(fig, "1_grip_holds_the_weight.png")


# 2 ---------------------------------------------------------------- the turn from flat to lined up
def g_turn(d, P):
    fig, ax = plt.subplots(figsize=(9, 4))
    arrive = {}
    for n in ORDER:
        t0, t1 = phase_t(d, n, 3)[0], phase_t(d, n, 5)[-1]  # lifted ... end of sliding on
        w = (d["t"] >= t0) & (d["t"] <= t1)
        tt, tl = d["t"][w] - t0, tilt_deg(d, n)[w]
        ax.plot(tt, tl, color=GC[n])
        ti = phase_t(d, n, 5)[0] - t0  # reaches the shaft
        arrive[n] = (ti, float(np.interp(ti, tt, tl)))
        ax.plot(*arrive[n], "o", ms=7, color=GC[n], mec="#fcfcfb", mew=1.5)
    tx, ty = arrive["gear40"]
    ax.text(0.2, 84, "lying flat", fontsize=9, color=INK2, va="top")
    ax.set_xlabel("seconds since lift-off")
    ax.set_ylabel("angle to shaft (°)")
    ax.set_ylim(-3, 95)
    ax.set_yticks([0, 30, 60, 90])
    gear_legend(ax, "upper right")
    title(fig, "2. The arm turns each gear from lying flat to lined up with its shaft",
          "Dot = the moment the gear reaches the shaft; 0° = lined up")
    fig.tight_layout()
    save(fig, "2_gear_turned_upright.png")


# 4-7 ------------------------------------------------------------- one bar per gear
def bars(fname, heading, sub, ylabel, vals, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(3)
    bs = ax.bar(x, vals, 0.55, color=[GC[n] for n in ORDER])
    for bar, v in zip(bs, vals):
        ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, [NAME[n] for n in ORDER])
    ax.set_ylim(0, max(vals) * 1.25)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)
    title(fig, heading, sub)
    fig.tight_layout()
    save(fig, fname)


if __name__ == "__main__":
    d, P = load()
    g_grip(d, P)
    g_turn(d, P)
    f = final_metrics(d, P)
    col = lambda k: [f[n][k] for n in ORDER]  # noqa: E731
    bars("3_push_needed_to_slide_on.png", "3. Only the gear that arrived turned needed a hard push",
         "The medium gear reached the shaft 13° off (graph 2) and the shaft knocked it straight", "push from shaft (N)",
         col("slide"), "{:.0f} N")
    bars("4_gap_to_the_plate.png", "4. Every gear went all the way on",
         f"Gap between gear and back plate, {max(col('gap')):.1f} mm or less for all",
         "gap to plate (mm)", col("gap"), "{:.2f} mm")
    bars("5_off_centre.png", "5. Every gear ended up centred on its shaft",
         "The hole is 0.5 mm bigger than the shaft, so the gear sits that much low",
         "off-centre (mm)", col("off"), "{:.2f} mm")
    bars("6_final_tilt.png", "6. Every gear ended up straight",
         "Angle between gear and shaft at the end; 0° = perfectly straight", "tilt (°)", col("tilt"), "{:.2f}°")
