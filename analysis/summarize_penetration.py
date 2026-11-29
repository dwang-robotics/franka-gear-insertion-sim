"""Summarise the gripper-into-gear penetration test (gear_results/penetration/<case>_<gear>/).

Run from C:\\IsaacLab:  uv run python gear_results/summarize_penetration.py
Prints, per run: how deep the fingers overlap the gear (logged contact penetration), peak forces, and whether it was placed.
Writes gear_results/penetration/summary.csv.
"""
import glob
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(HERE, "penetration")
CASES = ["steel_ke2500", "light_ke2500", "light_ke10000", "light_ke40000"]
GEARS = {"gear20": "small", "gear40": "medium", "gear60": "large"}


def load(path):
    with open(path) as f:
        cols = f.readline().strip().split(",")
    d = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1))
    return {c: d[:, i] for i, c in enumerate(cols)}


def tilt_deg(d, n):
    ax = Rotation.from_rotvec(np.c_[d[f"{n}_rx"], d[f"{n}_ry"], d[f"{n}_rz"]]).apply([0, 0, 1])
    return np.degrees(np.arccos(np.clip(-ax[:, 0], -1, 1)))


def one(case, n):
    run = os.path.join(SRC, f"{case}_{n}")
    main = [p for p in glob.glob(os.path.join(run, "*.csv")) if not p.endswith("_forces.csv")]
    forces = glob.glob(os.path.join(run, "*_forces.csv"))
    if not main or not forces:
        return None
    P = json.load(open(os.path.join(ROOT, "gear_assets", "x2_light" if case.startswith("light") else "x2", "params.json")))
    g = P["gears"][n]
    d, f = load(main[0]), load(forces[0])
    hold = (d["phase"] >= 2) & (d["phase"] <= 5)          # fingers closed on the gear: grip, lift, turn, insert
    fh = (f["phase"] >= 2) & (f["phase"] <= 5) if "phase" in f else np.ones(len(f[f"{n}_pen_fingers"]), bool)
    pen = f[f"{n}_pen_fingers"] * 1000                     # deepest finger-gear overlap, mm
    sink = (g["r_boss"] - d["finger_q"]) * 1000            # finger travel past the gear's outer surface, mm
    ins = d["phase"] == 5                                  # single-gear runs: every row is this gear
    fx = d[f"{n}_net_x"] - d[f"{n}_fL_x"] - d[f"{n}_fR_x"]
    w_end = d["t"] >= d["t"][-1] - 1.0
    gap = (P["wall_x"] - P["plate_t"] - d[f"{n}_x"][w_end].mean()) * 1000
    off = np.hypot(d[f"{n}_y"][w_end].mean() - g["shaft_y"], d[f"{n}_z"][w_end].mean() - P["plate_z"]) * 1000
    tilt = tilt_deg(d, n)[w_end][-1]
    return dict(case=case, gear=GEARS[n], mass_g=round(g["mass"] * 1000, 1),
                pen_peak_mm=round(np.nanmax(pen[fh]) if fh.any() else np.nan, 2),
                pen_hold_mm=round(np.nanmedian(pen[fh]) if fh.any() else np.nan, 2),
                sink_peak_mm=round(sink[hold].max(), 2),
                push_along_N=round((-fx[ins]).max(), 1) if ins.any() else np.nan,
                placed=bool(gap < 2.0 and off < 1.5 and tilt < 3.0),
                gap_mm=round(gap, 2), off_mm=round(off, 2), tilt_deg=round(tilt, 1))


rows = [r for c in CASES for n in GEARS if (r := one(c, n))]
keys = list(rows[0]) if rows else []
with open(os.path.join(SRC, "summary.csv"), "w") as fh:
    fh.write(",".join(keys) + "\n")
    for r in rows:
        fh.write(",".join(str(r[k]) for k in keys) + "\n")
print(f"{'case':15}{'gear':8}{'mass g':>8}{'pen pk':>8}{'pen typ':>8}{'sink pk':>8}{'push N':>8}  placed")
for r in rows:
    print(f"{r['case']:15}{r['gear']:8}{r['mass_g']:8}{r['pen_peak_mm']:8}{r['pen_hold_mm']:8}{r['sink_peak_mm']:8}"
          f"{r['push_along_N']:8}  {'yes' if r['placed'] else 'NO'} (gap {r['gap_mm']} mm, off {r['off_mm']} mm, tilt {r['tilt_deg']} deg)")
print(f"\n{len(rows)} of 12 runs found")
