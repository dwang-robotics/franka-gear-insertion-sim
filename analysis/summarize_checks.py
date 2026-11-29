"""Compare full three-gear runs: placement, finger penetration, seating push.

Run from C:\\IsaacLab:  uv run python gear_results/summarize_checks.py
Reads gear_results/full_light_ke40000 (the 2 ms baseline) and gear_results/checks/*/. Writes gear_results/checks/summary.csv.
"""
import glob
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = json.load(open(os.path.join(ROOT, "gear_assets", "x2_light", "params.json")))
GEARS = ["gear20", "gear40", "gear60"]
import sys

GROUP = sys.argv[1] if len(sys.argv) > 1 else "checks"   # folder under gear_results holding the runs
RUNS = {"baseline (2 ms, ke 40000, press 0.5)": os.path.join(HERE, "full_light_ke40000")} if GROUP == "checks" else {}
for d in sorted(glob.glob(os.path.join(HERE, GROUP, "*", ""))):
    RUNS[os.path.basename(os.path.dirname(d))] = d


def load(p):
    c = open(p).readline().strip().split(",")
    d = np.atleast_2d(np.loadtxt(p, delimiter=",", skiprows=1))
    return {k: d[:, i] for i, k in enumerate(c)}


rows = []
for name, run in RUNS.items():
    main = [p for p in glob.glob(os.path.join(run, "*.csv")) if not p.endswith("_forces.csv")]
    fl = glob.glob(os.path.join(run, "*_forces.csv"))
    if not main or not fl:
        print(f"{name}: no results")
        continue
    d, f = load(main[0]), load(fl[0])
    we = d["t"] >= d["t"][-1] - 1
    for i, n in enumerate(GEARS):
        g = P["gears"][n]
        ax = Rotation.from_rotvec(np.c_[d[n + "_rx"], d[n + "_ry"], d[n + "_rz"]]).apply([0, 0, 1])
        tilt = np.degrees(np.arccos(np.clip(-ax[:, 0], -1, 1)))[we][-1]
        gap = (P["wall_x"] - P["plate_t"] - d[n + "_x"][we].mean()) * 1000
        off = np.hypot(d[n + "_y"][we].mean() - g["shaft_y"], d[n + "_z"][we].mean() - P["plate_z"]) * 1000
        h = (f["gear"] == i) & (f["phase"] >= 2) & (f["phase"] <= 5)
        pen = f[n + "_pen_fingers"][h] * 1000
        ins = (d["gear"] == i) & (d["phase"] == 5)
        fx = d[n + "_net_x"] - d[n + "_fL_x"] - d[n + "_fR_x"]
        rows.append(dict(run=name, gear=n, placed=bool(gap < 2 and off < 1.5 and tilt < 3), gap_mm=round(gap, 2),
                         off_mm=round(off, 2), tilt_deg=round(tilt, 2), pen_peak_mm=round(pen.max(), 2),
                         pen_hold_mm=round(float(np.median(pen)), 2),
                         push_N=round((-fx[ins]).max(), 1) if ins.any() else np.nan))

os.makedirs(os.path.join(HERE, GROUP), exist_ok=True)
with open(os.path.join(HERE, GROUP, "summary.csv"), "w") as fh:
    fh.write(",".join(rows[0]) + "\n")
    for r in rows:
        fh.write(",".join(str(v) for v in r.values()) + "\n")
print(f"{'run':38}{'gear':8}{'placed':>7}{'gap':>7}{'off':>6}{'tilt':>6}{'pen pk':>8}{'pen typ':>8}{'push N':>8}")
for r in rows:
    print(f"{r['run']:38}{r['gear']:8}{'yes' if r['placed'] else 'NO':>7}{r['gap_mm']:7}{r['off_mm']:6}{r['tilt_deg']:6}"
          f"{r['pen_peak_mm']:8}{r['pen_hold_mm']:8}{r['push_N']:8}")
