"""Score the contact-force spikes and jitter of full three-gear runs.

Run from C:\\IsaacLab:  uv run python gear_results/score_smoothness.py <folder under gear_results> [run ...]
Per run and gear:
  sink    peak finger sink into the gear at grasp [mm]
  shove   largest sideways push of the floor on the gear while the fingers close (one finger arriving first) [N]
  kick    largest jolt on the gear while carried = |total force - weight| = mass x acceleration [N]
  seat    largest push of the plate/shaft along the shaft while seating [N]
  drop    largest extra vertical force of the shaft on the gear at release, above its weight [N]
  jitter  RMS of the grip and fixture forces minus their 20 ms running average, close..release [N] (0 = smooth)
  placed  gear ends seated on its shaft
Writes <folder>/smoothness.csv.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P = json.load(open(os.path.join(ROOT, "gear_assets", "x2_light", "params.json")))
GEARS = ["gear20", "gear40", "gear60"]
G = 9.81


def load(p):
    c = open(p).readline().strip().split(",")
    d = np.atleast_2d(np.loadtxt(p, delimiter=",", skiprows=1))
    return {k: d[:, i] for i, k in enumerate(c)}


def hp_rms(t, y):
    """RMS of y minus its 20 ms running average."""
    if len(y) < 10:
        return 0.0
    k = max(int(round(0.02 / np.median(np.diff(t)))), 1)
    avg = np.convolve(y, np.ones(k) / k, mode="same")
    r = (y - avg)[k:-k]
    return float(np.sqrt(np.mean(r ** 2))) if len(r) else 0.0


def score(run):
    main = [p for p in glob.glob(os.path.join(run, "*.csv")) if not p.endswith("_forces.csv")]
    fl = glob.glob(os.path.join(run, "*_forces.csv"))
    if not main or not fl:
        return []
    d, f = load(main[0]), load(fl[0])
    t, ph = d["t"], d["phase"]
    we = t >= t[-1] - 1
    out = []
    for i, n in enumerate(GEARS):
        g = P["gears"][n]
        mg = g["mass"] * G
        mine = d["gear"] == i
        fing = np.c_[[d[f"{n}_fL_{a}"] + d[f"{n}_fR_{a}"] for a in "xyz"]].T
        net = np.c_[d[n + "_net_x"], d[n + "_net_y"], d[n + "_net_z"]]
        env = net - fing                                   # floor, shaft, plate, wall, arm links
        r = dict(run=os.path.basename(run.rstrip("\\/")), gear=n)
        h = (f["gear"] == i) & (f["phase"] == 2)
        r["sink"] = round(float(f[n + "_pen_fingers"][h].max() * 1000), 2)
        s = mine & (ph == 2)
        r["shove"] = round(float(np.hypot(env[s, 0], env[s, 1]).max()), 2)
        s = mine & ((ph == 3) | (ph == 4))
        r["kick"] = round(float(np.linalg.norm(net[s] - [0, 0, mg], axis=1).max()), 2)
        s = mine & (ph == 5)
        r["seat"] = round(float((-env[s, 0]).max()), 2)
        s = mine & ((ph == 6) | ((ph == 7) & (t < t[np.flatnonzero(mine & (ph == 6))[-1]] + 0.3)))
        r["drop"] = round(float(max(env[s, 2].max() - mg, 0.0)), 2)
        s = mine & (ph >= 2) & (ph <= 6)
        grip = d[n + "_NL"][s] + d[n + "_NR"][s]
        r["jitter"] = round(hp_rms(t[s], grip) + hp_rms(t[s], np.linalg.norm(env[s], axis=1)), 3)
        ax = Rotation.from_rotvec(np.c_[d[n + "_rx"], d[n + "_ry"], d[n + "_rz"]]).apply([0, 0, 1])
        tilt = np.degrees(np.arccos(np.clip(-ax[:, 0], -1, 1)))[we][-1]
        gap = (P["wall_x"] - P["plate_t"] - d[n + "_x"][we].mean()) * 1000
        off = np.hypot(d[n + "_y"][we].mean() - g["shaft_y"], d[n + "_z"][we].mean() - P["plate_z"]) * 1000
        r["placed"] = bool(gap < 2 and off < 1.5 and tilt < 3)
        out.append(r)
    return out


if __name__ == "__main__":
    runs = []
    for a in sys.argv[1:]:
        p = os.path.join(HERE, a)
        runs += [p] if glob.glob(os.path.join(p, "*_forces.csv")) else sorted(glob.glob(os.path.join(p, "*", "")))
    rows = [r for run in runs for r in score(run)]
    keys = list(rows[0])
    dest = os.path.join(HERE, sys.argv[1].split("/")[0].split("\\")[0], "smoothness.csv")
    with open(dest, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")
    print(f"{'run':24}{'gear':8}{'sink mm':>8}{'shove N':>8}{'kick N':>8}{'seat N':>8}{'drop N':>8}{'jitter':>8}  placed")
    for r in rows:
        print(f"{r['run'][:23]:24}{r['gear']:8}{r['sink']:8}{r['shove']:8}{r['kick']:8}{r['seat']:8}{r['drop']:8}"
              f"{r['jitter']:8}  {'yes' if r['placed'] else 'NO'}")
