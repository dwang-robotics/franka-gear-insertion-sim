"""Finger-gear contact softness sweep (2x gears): graphs, one point each.

Run from C:\\IsaacLab:  uv run python gear_results/make_finger_graphs.py
Reads gear_results/finger_soft/x2_gears_*_fingerke<KE>.csv and *_fingerdefault.csv; writes gear_results/finger_soft/graphs/*.png
Only the finger shapes are softened (kd = 2 sqrt(ke), critical); gear, shaft and floor stay at ke 2500, kd 100.
"""
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(HERE, "finger_soft")
OUT = os.path.join(SRC, "graphs")
os.makedirs(OUT, exist_ok=True)
for old in glob.glob(os.path.join(OUT, "*.png")):
    os.remove(old)
P = json.load(open(os.path.join(ROOT, "gear_assets", "x2", "params.json")))

G = 9.81
ORDER = ["gear20", "gear40", "gear60"]
NAME = {"gear20": "small gear", "gear40": "medium gear", "gear60": "large gear"}
GC = {"gear20": "#2a78d6", "gear40": "#eb6834", "gear60": "#1baf7a"}
RAMP = ["#0b2f5e", "#104281", "#1c5cab", "#3987e5", "#6da7ec", "#a9cdf6"]  # stiff (dark) -> soft (light), one hue
# what happened to each gear (outcome chart); colour = how far it got
OUTCOME = {"seated": ("seated", "#d7eee3"), "lift": ("dropped\nwhile lifting", "#f6c9c4"),
           "turn": ("dropped\nwhile turning", "#f6c9c4"),
           "pulled": ("stuck to fingers,\npulled off shaft", "#fbe2b8"),
           "jam": ("jammed, then\npulled off shaft", "#fbe2b8")}
INK, INK2, GRID, BAND, FAIL = "#0b0b0b", "#52514e", "#e4e3df", "#f0efec", "#d03b3b"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 1.8,
})
FACE = P["wall_x"] - P["plate_t"]


def pair_softness(ke):
    """Finger-gear contact: MuJoCo averages each shape's solref (timeconst 2/kd, dampratio kd/(2 sqrt ke)).
    The Franka default finger solref (0.01 s, 1) is the same as ke 10000, kd 200 (stored here as ke 10000).
    Returns the pair timeconst and the spring stiffness relative to the default (k ~ 1/timeconst^2)."""
    kd = 2 * np.sqrt(ke)
    tc = 0.5 * (2 / kd + 2 / 100.0)
    return tc, (0.015 / tc) ** 2


def load(path):
    with open(path) as f:
        cols = f.readline().strip().split(",")
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return {c: d[:, i] for i, c in enumerate(cols)}


def tilt_deg(d, n):
    ax = Rotation.from_rotvec(np.c_[d[f"{n}_rx"], d[f"{n}_ry"], d[f"{n}_rz"]]).apply([0, 0, 1])
    return np.degrees(np.arccos(np.clip(-ax[:, 0], -1, 1)))


def rows(d, n, ph):
    return (d["gear"] == ORDER.index(n)) & (d["phase"] == ph)


def shaft_force(d, n):
    """Force on the gear from everything but the fingers (shaft + plate once lifted): (along, sideways, vertical).
    along = pushing the gear back off the shaft (-x), sideways = horizontal across the shaft (y)."""
    f = [d[f"{n}_net_{a}"] - d[f"{n}_fL_{a}"] - d[f"{n}_fR_{a}"] for a in "xyz"]
    return -f[0], f[1], f[2]


def metrics(d):
    out = {}
    w_end = d["t"] >= d["t"][-1] - 1.0
    for n in ORDER:
        g = P["gears"][n]
        mg = g["mass"] * G
        m = {}
        tc = d["t"][rows(d, n, 4)]
        w = (d["t"] >= tc[-1] - 1.0) & (d["t"] < tc[-1] - 0.5)  # carry measurement window
        m["carry_err"] = 100 * ((d[f"{n}_fL_z"][w] + d[f"{n}_fR_z"][w]).mean() - mg) / mg
        m["squeeze"] = (d[f"{n}_NL"][w] + d[f"{n}_NR"][w]).mean() / 2
        t0 = d["t"][rows(d, n, 2)][0]
        sink = (g["r_boss"] - d["finger_q"]) * 1000
        m["sink_peak"] = sink[(d["t"] >= t0) & (d["t"] <= t0 + 1.0)].max()
        m["sink_hold"] = sink[w].mean()
        ins = rows(d, n, 5)
        m["arrive"] = tilt_deg(d, n)[np.flatnonzero(ins)[0]]
        along, side, vert = shaft_force(d, n)
        m["along"], m["side"], m["vert"] = along[ins].max(), np.abs(side[ins]).max(), np.abs(vert[ins]).max()
        dy = (d[f"{n}_y"][w_end].mean() - g["shaft_y"]) * 1000
        dz = (d[f"{n}_z"][w_end].mean() - P["plate_z"]) * 1000
        m["gap"] = (FACE - d[f"{n}_x"][w_end].mean()) * 1000
        m["off"] = np.hypot(dy, dz)
        m["tilt"] = tilt_deg(d, n)[w_end][-1]
        m["seated"] = m["gap"] < 2.0 and m["off"] < 1.5 and m["tilt"] < 3.0
        # how far did it get: reached the shaft = still at shaft height when insertion starts
        fz = d[f"{n}_fL_z"] + d[f"{n}_fR_z"]
        reached = abs(d[f"{n}_z"][np.flatnonzero(ins)[0]] - P["plate_z"]) < 0.02
        if m["seated"]:
            m["outcome"] = "seated"
        elif reached:
            m["outcome"] = "jam" if m["along"] > 100 else "pulled"
        else:
            idx = np.flatnonzero(rows(d, n, 3) | rows(d, n, 4))
            held = idx[fz[idx] >= 0.3 * mg]
            last = held[-1] if len(held) else idx[0]
            m["outcome"] = "turn" if d["phase"][min(last + 1, idx[-1])] == 4 else "lift"
        # blank out readings that do not exist for this gear (nothing held, never reached the shaft, not seated)
        if not reached:
            for k in ("carry_err", "squeeze", "sink_hold", "arrive", "along", "side", "vert"):
                m[k] = np.nan
        if not m["seated"]:
            for k in ("gap", "off", "tilt"):
                m[k] = np.nan
        m["reached"] = reached
        out[n] = m
    return out


def title(fig, main, sub):
    head, _, rest = main.partition(". ")
    main = rest if head.isdigit() else main  # no graph numbers in titles; file names set the order
    fig.suptitle(main, x=0.01, y=1.0, ha="left", va="bottom", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.995, sub, ha="left", va="top", fontsize=10, color=INK2)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def vs_soft(fname, heading, sub, ylabel, key, fmt="{:.1f}", ref=None, ref_label=None):
    """One line per gear across the finger settings (stiff on the left, soft on the right)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(KES))
    for n in ORDER:
        y = np.array([M[ke][n][key] for ke in KES], dtype=float)
        # settings where the gear was dropped have no reading: the line simply stops there (no bridging)
        ax.plot(x, y, "-o", color=GC[n], ms=6, mec="#fcfcfb", mew=1.2, label=NAME[n])
        for xi, ke in zip(x, KES):
            if not M[ke][n]["seated"] and np.isfinite(M[ke][n][key]):
                ax.plot(xi, M[ke][n][key], "x", ms=11, mew=2.2, color=FAIL, zorder=5)
    if ref is not None:
        ax.axhline(ref, color=INK, lw=1, ls="--")
        if ref_label:
            ax.text(0, ref, " " + ref_label, va="bottom", fontsize=9, color=INK2)
    if any(not M[ke][n]["seated"] and np.isfinite(M[ke][n][key]) for ke in KES for n in ORDER):
        ax.plot([], [], "x", ms=9, mew=2, color=FAIL, label="gear not placed")
    ax.set_xticks(x, [XLAB[ke] for ke in KES])
    ax.set_xlim(-0.3, len(KES) - 0.7)
    ax.set_xlabel("finger stiffness (stiff → soft)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=9)
    title(fig, heading, sub)
    fig.tight_layout()
    save(fig, fname)


def outcome_chart():
    """Grid: one row per gear, one column per finger setting, each cell says what happened to that gear."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for i, n in enumerate(ORDER):
        for j, ke in enumerate(KES):
            text, colour = OUTCOME[M[ke][n]["outcome"]]
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, color=colour, lw=0))
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=8.5,
                    color=INK, fontweight="bold" if M[ke][n]["outcome"] == "seated" else "normal")
    ax.set_xlim(0, len(KES))
    ax.set_ylim(len(ORDER), 0)
    ax.set_xticks(np.arange(len(KES)) + 0.5, [XLAB[ke] for ke in KES])
    ax.set_yticks(np.arange(len(ORDER)) + 0.5, [NAME[n] for n in ORDER])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("finger stiffness (stiff → soft)")
    title(fig, "0. Only the stiffest fingers placed all three gears",
          "Softer fingers sink into the gear, then drop it or pull it back off the shaft")
    fig.tight_layout()
    save(fig, "0_what_happened.png")


def over_time(fname, heading, sub, ylabel, series, xlabel="seconds", ref=None, need_shaft=False):
    """One panel per gear, one line per finger setting. series(d, n) -> (t, y).
    need_shaft: leave out runs where that gear never reached the shaft."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, n in zip(axs, ORDER):
        gone = [ke for ke in KES if need_shaft and not M[ke][n]["reached"]]
        if gone:
            ax.text(1.0, 1.02, "dropped before the shaft: " + ", ".join(XLAB[ke].split("\n")[0] for ke in gone),
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=FAIL)
        for c, ke in zip(RAMP, KES):
            if ke in gone:
                continue
            t, y = series(D[ke], n)
            ax.plot(t, y, color=c, lw=1.5)
        if ref is not None:
            ax.axhline(ref, color=INK, lw=1, ls="--")
        ax.set_title(NAME[n], loc="left")
        ax.set_xlabel(xlabel)
    axs[0].set_ylabel(ylabel)
    for c, ke in zip(RAMP, KES):  # one shared legend under the panels, so no line is covered
        axs[0].plot([], [], color=c, lw=2.5, label=XLAB[ke].replace("\n", " "))
    title(fig, heading, sub)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=len(KES), fontsize=8.5,
               title="finger stiffness (dark = stiff, light = soft)", title_fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    save(fig, fname)


if __name__ == "__main__":
    D, M = {}, {}
    for path in glob.glob(os.path.join(SRC, "x2_gears_*_finger*.csv")):
        m = re.search(r"finger(?:ke([\d.]+)|default)\.csv", path)
        if m is None:  # e.g. the *_forces.csv force breakdowns
            continue
        ke = float(m.group(1)) if m.group(1) else 10000.0
        D[ke] = load(path)
        M[ke] = metrics(D[ke])
    KES = sorted(D, reverse=True)
    XLAB = {}
    for ke in KES:
        tc, rel = pair_softness(ke)
        XLAB[ke] = f"{rel:.0%}\nas stiff" if ke != 10000 else "default\n(stiffest)"
    print("finger settings:", ", ".join(f"ke {ke:g}: pair timeconst {pair_softness(ke)[0]:.3f} s" for ke in KES))
    for ke in KES:
        for n in ORDER:
            m = M[ke][n]
            print(f"ke {ke:6g} {n}: carry {m['carry_err']:+.3f}%  squeeze {m['squeeze']:.1f} N  sink peak {m['sink_peak']:.1f} "
                  f"hold {m['sink_hold']:.2f} mm  arrive {m['arrive']:.1f} deg  along {m['along']:.0f} side {m['side']:.0f} "
                  f"vert {m['vert']:.0f} N  gap {m['gap']:.2f} off {m['off']:.2f} tilt {m['tilt']:.2f}  "
                  f"{m['outcome']}")

    outcome_chart()
    # --- comparisons across the finger settings
    vs_soft("1_carry_weight_error.png", "1. The grip still carries the gear's weight",
            "How far the fingers' lift is from the gear's weight while it is held still (0 = exact)",
            "difference from weight (%)", "carry_err", "{:+.2f}%", 0)
    vs_soft("2_squeeze_force.png", "2. How hard each finger squeezes while carrying",
            "Push from one finger onto the gear", "squeeze (N)", "squeeze", "{:.0f} N")
    vs_soft("3_sink_peak.png", "3. Softer fingers sink deeper into the gear",
            "Depth when the fingers close. Every gear placed sank in under 10 mm",
            "depth (mm)", "sink_peak", "{:.1f} mm", 10.0, "10 mm")
    vs_soft("4_sink_hold.png", "4. How deep the fingers sit while carrying", "After the fingers settle",
            "depth (mm)", "sink_hold", "{:.2f} mm")
    vs_soft("5_arrival_angle.png", "5. How far the gear is turned when it reaches the shaft",
            "0° = lined up with the shaft", "angle (°)", "arrive", "{:.1f}°")
    vs_soft("6_peak_along_shaft.png", "6. Push back along the shaft",
            "Mostly the back plate pushing back as the gear is pressed on (20-30 N)",
            "biggest push (N)", "along", "{:.0f} N")
    vs_soft("7_peak_sideways.png", "7. Sideways push (left-right)",
            "Small: friction and small misalignments as the gear slides on", "biggest push (N)", "side", "{:.0f} N")
    vs_soft("16_peak_vertical.png", "16. Up-down push",
            "The gear resting on top of the shaft", "biggest push (N)", "vert",
            "{:.0f} N")
    vs_soft("8_final_gap.png", "8. Gap between the gear and the back plate at the end",
            "Only gears that ended up on the shaft", "gap (mm)", "gap", "{:.2f} mm")
    vs_soft("9_final_off_centre.png", "9. How far off-centre the gear ends up",
            "Only gears that ended up on the shaft; 0.5 mm (dashed) = resting in its slightly bigger hole",
            "off-centre (mm)", "off", "{:.2f} mm", 0.5)
    vs_soft("10_final_tilt.png", "10. How tilted the gear ends up",
            "Only gears that ended up on the shaft; 0° = straight", "tilt (°)", "tilt", "{:.2f}°")

    # --- over time, one line per finger setting
    def closing_depth(d, n):
        t0 = d["t"][rows(d, n, 2)][0]
        w = (d["t"] >= t0 - 0.05) & (d["t"] <= t0 + 1.2)
        return d["t"][w] - t0, (P["gears"][n]["r_boss"] - d["finger_q"][w]) * 1000

    def tilt_carry(d, n):
        t0, t1 = d["t"][rows(d, n, 3)][0], d["t"][rows(d, n, 5)][-1]
        w = (d["t"] >= t0) & (d["t"] <= t1)
        return d["t"][w] - t0, tilt_deg(d, n)[w]

    def insert_comp(k):
        def f(d, n):
            ins = rows(d, n, 5) | rows(d, n, 6)
            t0 = d["t"][rows(d, n, 5)][0]
            return d["t"][ins] - t0, shaft_force(d, n)[k][ins]
        return f

    over_time("11_closing_depth_over_time.png", "11. Finger depth into the gear while closing",
              "Dashed line = the gear's 6 mm wall", "depth (mm)", closing_depth,
              xlabel="seconds since the fingers started closing", ref=6.0)
    over_time("12_angle_over_time.png", "12. Gear angle from lift-off until it is on the shaft",
              "90° = lying flat, 0° = lined up with the shaft", "angle (°)", tilt_carry,
              xlabel="seconds since lift-off")
    over_time("13_along_shaft_force_over_time.png", "13. Horizontal push back along the shaft over time",
              "From when the gear starts sliding on until the fingers let go", "force (N)", insert_comp(0),
              xlabel="seconds since sliding on began", need_shaft=True)
    over_time("14_sideways_force_over_time.png", "14. Horizontal sideways push from the shaft over time",
              "Above or below 0 = pushed to one side or the other", "force (N)", insert_comp(1),
              xlabel="seconds since sliding on began", ref=0, need_shaft=True)
    over_time("15_vertical_force_over_time.png", "15. Vertical push from the shaft over time",
              "Settles at the gear's weight once the fingers let go", "force (N)", insert_comp(2),
              xlabel="seconds since sliding on began", ref=0, need_shaft=True)
