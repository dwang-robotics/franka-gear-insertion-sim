# Franka gear insertion onto wall shafts in Isaac Lab (Newton / MuJoCo Warp).
#
# Assets come from "Gear Assembly.step" (gear_assets/build_gear_assets.py): a 120 x 60 mm base plate
# mounted on a wall at x = 0.62 m with three horizontal 10 mm shafts pointing at the robot, and three
# module-1 spur gears (20T, 40T, 60T, steel, 27 / 140 / 283 g) with 10 mm bores, lying teeth-down on the floor.
#
# For each gear (20T, then 40T, then 60T):
#   approach above -> descend -> close on the boss (fingers along world x)
#   -> lift -> rotate the hand 90 deg about world y so it points at the wall (fingers now vertical)
#   -> pre-insert 20 mm in front of the shaft tip -> slide on (gear position servoed onto the shaft axis)
#   -> open -> retract. The shaft then carries the gear's whole weight.
#
# Measured:
#   carry (fingers vertical): vertical finger force on the gear vs m*g, top/bottom finger normal forces
#   insertion: peak force from the fixture (shaft + plate) on the gear while sliding on
#   final: contact force from the fixture on each gear vs m*g (should be (0, 0, m g)), and placement accuracy
#          (seating gap to the plate, radial offset from the shaft axis, axis tilt, angle about the axis)
#
# Run from C:\IsaacLab:
#   uv run python franka_gear_test.py
#   uv run python franka_gear_test.py --ke 100 --kd 20          (soft contact)
#   uv run python franka_gear_test.py --visualizer newton_gl
#   uv run python franka_gear_test.py --probe                   (print the finger collision shapes and exit)

import argparse
import os
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Franka gear insertion onto wall shafts.")
parser.add_argument("--drive-force", type=float, default=20.0, help="finger drive force [N] (splits over 2 fingers); raised per gear to --grip-safety x what friction needs to hold the gear")
parser.add_argument("--grip-safety", type=float, default=2.5, help="grip force / force needed to hold the gear by friction")
parser.add_argument("--scale", type=float, default=1.0, help="gear + fixture size (assets from build_gear_assets.py --scale)")
parser.add_argument("--finger-k", type=float, default=None, help="finger drive stiffness [N/m]")
parser.add_argument("--mu", type=float, default=0.5, help="friction of the gears, fixture and ground")
parser.add_argument("--dt", type=float, default=0.002, help="physics timestep [s]")
parser.add_argument("--grip-z", type=float, default=None, help="grip height on the gear, from its tooth face [m] (boss: 10-20 mm; the pads are 16.4 mm tall, so 19 mm keeps them off the teeth)")
parser.add_argument("--servo-max", type=float, default=0.008, help="largest servo correction [m]")
parser.add_argument("--servo", type=float, default=4.0, help="lateral servo gain of the gear onto the shaft axis [1/s] (0 = off)")
parser.add_argument("--preload", type=float, default=0.0005, help="how far past the plate face the gear is pushed [m]")
# slow, settled descent: at 1 s / 2 mm the hand swerved ~8 mm on the way down, knocked the medium gear and grabbed it
# 8.6 mm off-centre, so it twisted 13 deg in the grip and hit the shaft at 78 N (3 s / 0.5 mm: 1.9 mm, 3 deg, 13 N)
parser.add_argument("--close-speed", type=float, default=None,
                    help="finger closing/opening speed limit [m/s per finger] (default: target jumps, fingers close at ~0.8 m/s)")
parser.add_argument("--seat-from-hand", action="store_true",
                    help="aim the insertion from the gear's measured position in the hand, not the planned grip height")
parser.add_argument("--smooth-handoff", action="store_true",
                    help="no command jump when switching between hand-target control and the planned joint moves (the turn)")
parser.add_argument("--set-down", type=float, default=0.0,
                    help="before releasing, lower the gear this far onto the shaft [m] (bore clearance 0.0005), so it does not drop")
parser.add_argument("--descend-time", type=float, default=3.0, help="time to lower the open hand onto the gear [s]")
parser.add_argument("--above-tol", type=float, default=0.0005, help="how still the hand must be above the gear before descending [m]")
parser.add_argument("--light", action="store_true", help="use the lighter gears from build_gear_assets.py --small-mass")
parser.add_argument("--gear-ke", type=float, default=None,
                    help="contact stiffness on the gears' own collision shapes (default: same as everything else)")
parser.add_argument("--gear-kd", type=float, default=None, help="contact damping on the gears' collision shapes (default 2 sqrt(ke))")
parser.add_argument("--gears", default="gear20,gear40,gear60", help="insertion order")
parser.add_argument("--integrator", choices=["euler", "implicitfast"], default="euler")
parser.add_argument("--ke", type=float, default=None, help="contact stiffness (default 2.5e3)")
parser.add_argument("--kd", type=float, default=None, help="contact damping (default 100)")
parser.add_argument("--finger-ke", type=float, default=None,
                    help="contact stiffness of the finger shapes only (the finger-gear contact mixes it 50/50 with the gear's)")
parser.add_argument("--finger-kd", type=float, default=None,
                    help="contact damping of the finger shapes only (default: critical, 2*sqrt(finger-ke))")
parser.add_argument("--gap", type=float, default=0.002, help="contact detection gap [m] (Isaac Lab default 0.01 makes every gear box a floor contact)")
parser.add_argument("--njmax", type=int, default=8000, help="MuJoCo constraint rows per world")
parser.add_argument("--nconmax", type=int, default=3000, help="MuJoCo contacts per world")
parser.add_argument("--render-every", type=int, default=10, help="with a visualizer, redraw every N physics steps")
parser.add_argument("--record", default=None, help="with --visualizer newton_gl: write an mp4 of the run to this path")
parser.add_argument("--record-every", type=int, default=50, help="capture a video frame every N physics steps")
parser.add_argument("--record-fps", type=int, default=30, help="frame rate of the recorded video")
parser.add_argument("--record-clips", action="store_true",
                    help="record only each gear's placement, one close-up clip per gear; --record is then a folder")
parser.add_argument("--payload-ff", type=int, default=1, help="1 = add the held gear's weight to the arm torques (J^T F)")
parser.add_argument("--turn-time", type=float, default=None, help="duration of the 90 deg turn toward the wall [s] (default 3 s x scale)")
parser.add_argument("--probe", action="store_true", help="print the finger collision shapes and exit")
parser.add_argument("--contact-probe", action="store_true",
                    help="with --finger-ke: print every body geom's ke/kd/solref before the change, then exit")
parser.add_argument("--out", default="gear_results", help="folder for the CSV logs and plots")
add_launcher_args(parser)
args_cli = parser.parse_args()

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.utils import configclass, instantiate, replace
from isaaclab.utils.math import quat_apply, subtract_frame_transforms

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonShapeCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg

from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG  # isort:skip

import sys  # isort:skip

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gear_assets"))
from panda_kin import HI, LO, fk_hand, ik_hand  # isort:skip

G = 9.81
HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "gear_assets") if args_cli.scale == 1.0 else os.path.join(HERE, "gear_assets", f"x{args_cli.scale:g}")
if args_cli.light:  # gears built with build_gear_assets.py --small-mass (gear_assets/x{S}_light)
    ASSETS = os.path.join(HERE, "gear_assets", f"x{args_cli.scale:g}_light")
import json  # isort:skip

with open(os.path.join(ASSETS, "params.json")) as _fh:
    PARAMS = json.load(_fh)
SC = PARAMS["scale"]
if args_cli.grip_z is None:  # on the boss (z 10S..20S); 19 mm at 1x keeps the 16.4 mm pads off the teeth
    args_cli.grip_z = 0.010 * SC + 0.0092  # pads (16.4 mm) start 1 mm above the teeth: as close to the COM as possible
if args_cli.finger_k is None:  # stiff enough that the finger target stays inside the joint range at high drive forces
    args_cli.finger_k = 1000.0 if SC == 1.0 else 10000.0
TCP_OFFSET = np.array([0.0, 0.0, 0.1034])  # panda_hand -> point between the fingertips
FINGER_OPEN = 0.04

# fixture geometry (must match build_gear_assets.py)
WALL_X, PLATE_Z, PLATE_T = PARAMS["wall_x"], PARAMS["plate_z"], PARAMS["plate_t"]  # the Franka can point at the wall only from z ~0.55 m up
PLATE_FACE_X = WALL_X - PLATE_T  # the gears' tooth faces seat here
SHAFT_TIP_X = PLATE_FACE_X - PARAMS["shaft_len"]  # end of the cylindrical part (the capsule's round tip adds shaft_r)
SHAFT_TIP_R = PARAMS["shaft_r"]
PRE_GAP = 0.020  # tooth face this far in front of the round shaft tip before sliding on

# gear: boss radius, mass [kg] (from build_gear_assets.py), shaft axis y in the world, floor position
FLOOR = {"gear20": (0.45, 0.30), "gear40": (0.42, -0.25), "gear60": (0.32, -0.42)}
GEARS = {n: dict(**PARAMS["gears"][n], floor=FLOOR[n]) for n in ("gear20", "gear40", "gear60")}
ORDER = args_cli.gears.split(",")

# hand orientations (columns = hand x, y, z in the world). Pickup: pointing down, fingers along world x.
# Insert: the same grip rotated -90 deg about world y: pointing at the wall (+x), fingers vertical (left finger up).
R_PICK = Rotation.from_matrix(np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float).T)
R_INSERT = Rotation.from_euler("y", -90, degrees=True) * R_PICK

material = UsdPhysicsRigidBodyMaterialCfg(static_friction=args_cli.mu, dynamic_friction=args_cli.mu)

robot_cfg = replace(FRANKA_PANDA_HIGH_PD_CFG, prim_path="{ENV_REGEX_NS}/Robot")
robot_cfg.spawn.variants["Physics"] = "mujoco"
robot_cfg.spawn.rigid_props = [robot_cfg.spawn.rigid_props, MujocoRigidBodyCfg(gravcomp=1.0)]
robot_cfg.actuators["panda_hand"].stiffness = args_cli.finger_k
robot_cfg.actuators["panda_hand"].damping = 2 * np.sqrt(args_cli.finger_k * 0.1)

FINGERS = ["{ENV_REGEX_NS}/Robot/Geometry/.*/panda_leftfinger", "{ENV_REGEX_NS}/Robot/Geometry/.*/panda_rightfinger"]


def gear_cfg(name):
    x, y = GEARS[name]["floor"]
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSETS, f"{name}.usda")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, 0.0005)),
    )


def gear_sensor(name):
    # forces on the gear: net (everything) and per finger (0 = left, 1 = right)
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/" + name, update_period=0.0, filter_prim_paths_expr=FINGERS, track_friction_forces=True
    )


@configclass
class GearSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(physics_material=material))
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=3000.0))
    robot = robot_cfg
    fixture = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Fixture", spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(ASSETS, "fixture.usda")))
    gear20 = gear_cfg("gear20")
    gear40 = gear_cfg("gear40")
    gear60 = gear_cfg("gear60")
    gear20_contact = gear_sensor("gear20")
    gear40_contact = gear_sensor("gear40")
    gear60_contact = gear_sensor("gear60")


def min_jerk(s):
    s = float(np.clip(s, 0.0, 1.0))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def set_finger_contact(ke, kd):
    """Give only the finger shapes their own contact stiffness/damping, then push it into the MuJoCo model.
    MuJoCo averages the two shapes' solref (timeconst = 2/kd, dampratio = kd/(2 sqrt(ke))) for each contact."""
    from isaaclab_newton.physics.newton_manager import NewtonManager
    from newton import ModelFlags

    model, solver = NewtonManager.get_model(), NewtonManager._solver
    body = model.shape_body.numpy()
    ids = [s for s in range(model.shape_count) if body[s] >= 0 and "finger" in model.body_label[body[s]]]
    assert ids, "no finger shapes found"
    ske, skd = model.shape_material_ke.numpy(), model.shape_material_kd.numpy()
    if args_cli.contact_probe:
        sr0 = solver.mjw_model.geom_solref.numpy()[0]
        g2s0 = solver.mjc_geom_to_newton_shape.numpy()[0]
        mode = getattr(model, "shape_mjc_solref_mode", None)
        mode = mode.numpy() if mode is not None else None
        print("probe: use_mujoco_contacts", getattr(solver, "use_mujoco_contacts", "?"))
        for g in range(len(g2s0)):
            s = g2s0[g]
            if s >= 0 and body[s] >= 0:
                print(f"probe: geom {g:3d} shape {s:3d} {model.body_label[body[s]][-24:]:24s} ke {ske[s]:g} kd {skd[s]:g} "
                      f"solref {np.round(sr0[g], 4)} mode {None if mode is None else mode[s]}")
    ske[ids], skd[ids] = ke, kd
    model.shape_material_ke.assign(ske)
    model.shape_material_kd.assign(skd)
    # The Franka fingers come with an authored MuJoCo solref (0.01, 1) in RAW mode, which Newton copies as-is and
    # ignores ke/kd. Write the converted solref there too so the change applies whatever the mode is.
    mj = getattr(model, "mujoco", None)
    if mj is not None and getattr(mj, "solref", None) is not None:
        msr = mj.solref.numpy()
        msr[ids] = (2.0 / kd, kd / (2.0 * np.sqrt(ke)))
        mj.solref.assign(msr)
        if getattr(mj, "solref_mode", None) is not None:
            print("finger solref mode was", mj.solref_mode.numpy()[ids])
    solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)
    # check: solref of the finger geoms in the solver vs a gear geom
    sr = solver.mjw_model.geom_solref.numpy()[0]
    g2s = solver.mjc_geom_to_newton_shape.numpy()[0]
    fing = [sr[g] for g in range(len(g2s)) if g2s[g] in ids]
    gear = next(sr[g] for g in range(len(g2s)) if g2s[g] >= 0 and body[g2s[g]] >= 0
                and "gear" in model.body_label[body[g2s[g]]])
    tc = 0.5 * (fing[0][0] + gear[0])
    dr = 0.5 * (fing[0][1] + gear[1])
    print(f"finger contact: ke {ke:g} kd {kd:g} on {len(ids)} finger shapes -> finger solref {np.round(fing[0], 4)}, "
          f"gear solref {np.round(gear, 4)}, finger-gear pair timeconst {tc:.4f} s dampratio {dr:.3f}")


def set_gear_contact(ke, kd):
    """Contact stiffness/damping on the gears' own collision shapes (bore, boss and teeth boxes). MuJoCo averages the
    solref of the two shapes in a contact, so this sets the gear's side of every gear contact: fingers, shaft, plate."""
    from isaaclab_newton.physics.newton_manager import NewtonManager
    from newton import ModelFlags

    model, solver = NewtonManager.get_model(), NewtonManager._solver
    body = model.shape_body.numpy()
    ids = [s for s in range(model.shape_count) if body[s] >= 0 and any(f"/{n}" in model.body_label[body[s]] for n in GEARS)]
    assert ids, "no gear shapes found"
    ske, skd = model.shape_material_ke.numpy(), model.shape_material_kd.numpy()
    ske[ids], skd[ids] = ke, kd
    model.shape_material_ke.assign(ske)
    model.shape_material_kd.assign(skd)
    mj = getattr(model, "mujoco", None)
    if mj is not None and getattr(mj, "solref", None) is not None:
        msr = mj.solref.numpy()
        msr[ids] = (2.0 / kd, kd / (2.0 * np.sqrt(ke)))
        mj.solref.assign(msr)
    solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)
    sr = solver.mjw_model.geom_solref.numpy()[0]
    g2s = solver.mjc_geom_to_newton_shape.numpy()[0]
    gear = [sr[g] for g in range(len(g2s)) if g2s[g] in ids]
    print(f"gear contact: ke {ke:g} kd {kd:g} on {len(ids)} gear collision shapes -> gear solref {np.round(gear[0], 4)}")


def dump_contacts(gear, t, gear_pose):
    """Debug (env GEAR_CONTACTS=<gear>): every contact on this gear while it slides on, grouped by the other shape and
    the gear part, with the force on the gear split into normal and friction, world x = along the shaft."""
    import warp as wp
    from mujoco_warp import contact_force
    from isaaclab_newton.physics.newton_manager import NewtonManager

    model, solver = NewtonManager.get_model(), NewtonManager._solver
    m, d = solver.mjw_model, solver.mjw_data
    n = int(d.nacon.numpy()[0])
    if n == 0:
        return
    geom = d.contact.geom.numpy()[:n]
    frame = d.contact.frame.numpy()[:n]
    pos = d.contact.pos.numpy()[:n]
    out = wp.zeros(n, dtype=wp.spatial_vector, device=d.contact.pos.device)
    contact_force(m, d, wp.array(np.arange(n, dtype=np.int32), device=out.device), False, out)
    f = out.numpy()[:, :3]  # contact frame: normal, tangent1, tangent2 (force on geom 1)
    g2s = solver.mjc_geom_to_newton_shape.numpy()[0]
    body = model.shape_body.numpy()
    label = lambda s: (model.shape_label[s] if 0 <= s < len(model.shape_label) else str(s)).split("/")[-1]  # noqa: E731
    is_gear = lambda s: s >= 0 and body[s] >= 0 and f"/{gear}" in model.body_label[body[s]]  # noqa: E731
    gp, gr = gear_pose(gear)
    face_dist = (PLATE_FACE_X - gp[0]) * 1000
    groups = {}
    for i in range(n):
        s0, s1 = g2s[geom[i, 0]], g2s[geom[i, 1]]
        if is_gear(s1):
            mine, other, sign = s1, s0, 1.0
        elif is_gear(s0):
            mine, other, sign = s0, s1, -1.0
        else:
            continue
        fn = sign * f[i, 0] * frame[i, 0]
        ft = sign * (f[i, 1] * frame[i, 1] + f[i, 2] * frame[i, 2])
        olab = model.body_label[body[other]].split("/")[-1] if other >= 0 and body[other] >= 0 else label(other)
        key = (olab, label(mine).rstrip("0123456789_"))
        z = gr.inv().apply(pos[i] - gp)[2] * 1000
        gsum = groups.setdefault(key, [0, np.zeros(3), np.zeros(3), 0.0, []])
        gsum[0] += 1
        gsum[1] += fn
        gsum[2] += ft
        gsum[3] += abs(f[i, 0])
        gsum[4].append(z)
    for (olab, mlab), (k, fn, ft, nn, zs) in sorted(groups.items()):
        print(f"CONTACT t={t:6.3f} dist_to_plate={face_dist:6.2f}mm gear part {mlab:12s} vs {olab:14s} x{k:2d} "
              f"|normal|={nn:6.2f}N normal_x={fn[0]:7.2f} friction_x={ft[0]:7.2f} normal_yz={np.round(fn[1:], 2)} "
              f"depth-in-gear z={min(zs):5.1f}..{max(zs):5.1f}mm")


SOURCES = ["fingerL", "fingerR", "robot", "shaft", "plate", "wall", "ground", "gear"]  # what pushes on a gear
ARM_DOFS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
FLOG = []  # force breakdown rows, saved next to the main CSV as <tag>_forces.csv
_FB = {}


def force_breakdown():
    """Every contact force, sorted by who pushes whom. Returns (per gear [len(ORDER), len(SOURCES), 6] = normal xyz +
    friction xyz on that gear in the world frame; the robot's contacts with the fixture/floor [6]; and per arm dof
    [9 x 4] = motor, gravity compensation, contacts + joint limits, gravity + motion (bias) torques)."""
    import warp as wp
    from mujoco_warp import contact_force
    from isaaclab_newton.physics.newton_manager import NewtonManager

    model, solver = NewtonManager.get_model(), NewtonManager._solver
    m, d = solver.mjw_model, solver.mjw_data
    if not _FB:  # classify every shape once
        body = model.shape_body.numpy()
        cls = []
        for s in range(model.shape_count):
            b = body[s]
            lab = model.body_label[b] if b >= 0 else model.shape_label[s].lower()
            if b >= 0:
                g = next((n for n in ORDER if f"/{n}" in lab), None)
                cls.append(("gear", g) if g else ("fingerL", None) if "leftfinger" in lab else
                           ("fingerR", None) if "rightfinger" in lab else ("robot", None))
            else:
                cls.append((next((k for k in ("shaft", "plate", "wall") if k in lab), "ground"), None))
        _FB["cls"] = cls
        _FB["g2s"] = solver.mjc_geom_to_newton_shape.numpy()[0]
        mjm = solver.mj_model
        names = [mjm.joint(int(mjm.dof_jntid[i])).name for i in range(mjm.nv)]
        _FB["dofs"] = [next(i for i, nm in enumerate(names) if nm.endswith(j)) for j in ARM_DOFS]
    cls, g2s = _FB["cls"], _FB["g2s"]
    gear_f = np.zeros((len(ORDER), len(SOURCES), 6))
    robot_env = np.zeros(6)
    pen = np.zeros((len(ORDER), 2))  # deepest overlap [m] of each gear with the fingers / with the shaft+plate
    n = int(d.nacon.numpy()[0])
    if n:
        geom = d.contact.geom.numpy()[:n]
        frame = d.contact.frame.numpy()[:n]
        dist = d.contact.dist.numpy()[:n]
        for i in range(n):
            c0, c1 = cls[g2s[geom[i, 0]]], cls[g2s[geom[i, 1]]]
            for me, other in ((c0, c1), (c1, c0)):
                if me[0] == "gear":
                    k = 0 if other[0] in ("fingerL", "fingerR") else 1 if other[0] in ("shaft", "plate") else None
                    if k is not None:
                        pen[ORDER.index(me[1]), k] = max(pen[ORDER.index(me[1]), k], -dist[i])
        out = wp.zeros(n, dtype=wp.spatial_vector, device=d.contact.pos.device)
        contact_force(m, d, wp.array(np.arange(n, dtype=np.int32), device=out.device), False, out)
        f = out.numpy()[:, :3]
        for i in range(n):
            c0, c1 = cls[g2s[geom[i, 0]]], cls[g2s[geom[i, 1]]]
            on1 = np.r_[f[i, 0] * frame[i, 0], f[i, 1] * frame[i, 1] + f[i, 2] * frame[i, 2]]  # force on geom 1
            for (me, other, F) in ((c1, c0, on1), (c0, c1, -on1)):
                if me[0] == "gear":
                    gear_f[ORDER.index(me[1]), SOURCES.index(other[0])] += F
                elif me[0] in ("fingerL", "fingerR", "robot") and other[0] in ("shaft", "plate", "wall", "ground"):
                    robot_env += F
    q = lambda a: getattr(d, a).numpy()[0][_FB["dofs"]]  # noqa: E731
    arm = np.stack([q("qfrc_actuator"), q("qfrc_gravcomp"), q("qfrc_constraint"), q("qfrc_bias")], axis=1)
    return gear_f, robot_env, arm, pen


def probe_shapes():
    from isaaclab_newton.physics.newton_manager import NewtonManager

    model = NewtonManager.get_model()
    body = model.shape_body.numpy()
    st = model.shape_type.numpy()
    scale = model.shape_scale.numpy()
    xf = model.shape_transform.numpy()
    for s in range(model.shape_count):
        b = body[s]
        lab = model.body_label[b] if b >= 0 else "world"
        if "finger" in lab or "hand" in lab:
            print(f"shape {s:3d} body {lab:40s} type {st[s]} scale {np.round(scale[s], 4)} pos {np.round(xf[s][:3], 4)} quat {np.round(xf[s][3:], 3)}")


def main():
    shape = NewtonShapeCfg(mu=args_cli.mu, gap=args_cli.gap)
    if args_cli.ke is not None:
        shape.ke = args_cli.ke
    if args_cli.kd is not None:
        shape.kd = args_cli.kd
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(cone="elliptic", impratio=100.0, integrator=args_cli.integrator,
                                   njmax=args_cli.njmax, nconmax=args_cli.nconmax),
        default_shape_cfg=shape,
    )
    sim_cfg = sim_utils.SimulationCfg(dt=args_cli.dt, device=args_cli.device, physics=physics)
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view(eye=(0.0, -0.95, 0.85), target=(0.5, 0.0, 0.45))
        scene = instantiate(GearSceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()
        if args_cli.probe:
            probe_shapes()
            return

        robot = scene["robot"]
        gears = {n: scene[n] for n in GEARS}
        sensors = {n: scene[f"{n}_contact"] for n in GEARS}
        dev = sim.device
        dt = sim.get_physics_dt()

        robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
        robot.set_joint_position_target_index(target=robot.data.default_joint_pos.torch.clone())
        robot.reset()
        scene.write_data_to_sim()
        if args_cli.finger_ke is not None:
            set_finger_contact(args_cli.finger_ke, args_cli.finger_kd or 2.0 * np.sqrt(args_cli.finger_ke))
            if args_cli.contact_probe:
                return
        if args_cli.gear_ke is not None:
            set_gear_contact(args_cli.gear_ke, args_cli.gear_kd or 2.0 * np.sqrt(args_cli.gear_ke))
        for _ in range(int(0.3 / dt)):  # let the gears settle on the floor
            sim.step(render=False)
            scene.update(dt)
        viewing = bool(getattr(args_cli, "visualizer", None))
        rec = dict(viz=None, proc=None, n=0, path=args_cli.record, clip=None)
        if args_cli.record:
            rec["viz"] = next((v for v in getattr(sim, "visualizers", []) if hasattr(v, "render_rgb_array")), None)
            assert rec["viz"] is not None, "--record needs a frame-capable visualizer (--visualizer newton_gl)"

        def end_clip():
            if rec["proc"] is not None:
                rec["proc"].stdin.close()
                rec["proc"].wait()
                print(f"video: {rec['path']} ({rec['n']} frames at {args_cli.record_fps} fps)")
            rec["proc"], rec["n"] = None, 0

        def clip_camera(gear):
            """Close-up of the gear's shaft, from the side and a little above."""
            tgt = np.array([PLATE_FACE_X - 0.02 * SC, GEARS[gear]["shaft_y"], PLATE_Z])
            eye = tgt + np.array([-0.10, -0.32, 0.10]) * SC
            sim.set_camera_view(eye=tuple(float(v) for v in eye), target=tuple(float(v) for v in tgt))

        def capture():
            """Grab the viewer image and pipe it to ffmpeg (started on the first frame, when the size is known)."""
            import shutil
            import subprocess

            try:
                frame = rec["viz"].render_rgb_array()
            except RuntimeError:  # viewer window closed: keep what was recorded, carry on without video
                print(f"viewer closed at t={state['t']:.2f} s: recording stops here")
                end_clip()
                rec["viz"] = None
                return
            if frame is None:
                return
            frame = np.ascontiguousarray(np.asarray(frame)[..., :3], dtype=np.uint8)
            if rec["proc"] is None:
                h, w = frame.shape[:2]
                os.makedirs(os.path.dirname(os.path.abspath(rec["path"])), exist_ok=True)
                rec["proc"] = subprocess.Popen(
                    [shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{w}x{h}", "-r", str(args_cli.record_fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", rec["path"]],
                    stdin=subprocess.PIPE)
            rec["proc"].stdin.write(frame.tobytes())
            rec["n"] += 1

        arm = SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
        arm.resolve(scene)
        finger = SceneEntityCfg("robot", joint_names=["panda_finger_joint1"])
        finger.resolve(scene)
        hand_idx = arm.body_ids[0]
        jac_idx = hand_idx - 1 if robot.is_fixed_base else hand_idx
        jac_cols = [j + robot.num_base_dofs for j in arm.joint_ids]
        ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"), num_envs=1, device=dev
        )

        def hand_pose():
            p = robot.data.body_pose_w.torch[0, hand_idx].cpu().numpy()
            return p[:3], Rotation.from_quat(p[3:7])

        def tcp_pose():
            p, r = hand_pose()
            return p + r.apply(TCP_OFFSET), r

        def gear_pose(name):
            p = gears[name].data.root_link_pose_w.torch[0].cpu().numpy()
            return p[:3], Rotation.from_quat(p[3:7])

        state = dict(t=0.0, q_f=FINGER_OPEN, q_f_cmd=FINGER_OPEN, corr=np.zeros(3), servo=None, q_cmd=None, qd_cmd=np.zeros(7),
                     q_last=None, q_off=None)
        log = []

        def step(tcp_tgt, r_tgt, phase, gear):
            """One physics step toward a TCP target; returns nothing, appends to the log."""
            t = state["t"]
            tgt = np.asarray(tcp_tgt) + state["corr"]
            hand_tgt = tgt - r_tgt.apply(TCP_OFFSET)
            cmd = torch.tensor([list(hand_tgt) + list(r_tgt.as_quat())], device=dev, dtype=torch.float32)
            ik.set_command(cmd)
            jac = robot.data.body_link_jacobian_w.torch[:, jac_idx, :, jac_cols]
            hp = robot.data.body_pose_w.torch[:, hand_idx]
            root = robot.data.root_pose_w.torch
            hp_b, hq_b = subtract_frame_transforms(root[:, :3], root[:, 3:7], hp[:, :3], hp[:, 3:7])
            q_meas = robot.data.joint_pos.torch[:, arm.joint_ids]
            if state["q_cmd"] is not None:  # joint-space move
                q_tgt = torch.tensor([state["q_cmd"]], device=dev, dtype=torch.float32)
            else:
                q_tgt = ik.compute(hp_b, hq_b, jac, q_meas)
                if args_cli.smooth_handoff and state["q_off"] is not None:
                    # after a joint move: keep its command offset (the arm's sag) and fade it out, instead of jumping
                    q_tgt = q_tgt + torch.tensor([state["q_off"]], device=dev, dtype=torch.float32)
                    state["q_off"] = state["q_off"] * np.exp(-dt / 0.3)
            state["q_last"] = q_tgt[0].cpu().numpy().copy()
            robot.set_joint_position_target_index(target=q_tgt, joint_ids=arm.joint_ids)
            # velocity feed-forward during joint moves, so the drive damping does not fight the motion
            # payload gravity feed-forward: the torques that hold the gear's weight at its COM (tau = J^T [F; r x F])
            nm_ff = sensors[gear].data.normal_force_matrix_w.torch[0, 0]
            tau = torch.zeros((1, 7), device=dev)
            if args_cli.payload_ff and phase in (2, 3, 4, 5) and torch.linalg.norm(nm_ff, dim=-1).sum().item() > 1.0:
                f = torch.tensor([0.0, 0.0, GEARS[gear]["mass"] * G], device=dev)
                r = gears[gear].data.root_com_pos_w.torch[0] - robot.data.body_pose_w.torch[0, hand_idx, :3]
                w = torch.cat([f, torch.linalg.cross(r, f)])
                tau = (jac[0].T @ w)[None]
            robot.set_joint_effort_target_index(target=tau, joint_ids=arm.joint_ids)
            robot.set_joint_velocity_target_index(target=torch.tensor([state["qd_cmd"]], device=dev, dtype=torch.float32),
                                                  joint_ids=arm.joint_ids)
            # finger target: jumps straight to q_f, or (--close-speed) moves toward it at that speed per finger
            if args_cli.close_speed:
                step_q = args_cli.close_speed * dt
                state["q_f_cmd"] += float(np.clip(state["q_f"] - state["q_f_cmd"], -step_q, step_q))
            else:
                state["q_f_cmd"] = state["q_f"]
            robot.set_joint_position_target_index(target=torch.full((1, 1), state["q_f_cmd"], device=dev), joint_ids=finger.joint_ids)
            scene.write_data_to_sim()
            want = rec["viz"] is not None
            if want and args_cli.record_clips:
                # one clip per gear: the 1 s hold in front of the shaft, sliding on, release
                in_clip = phase in (5, 6) or (phase == 4 and state["servo"] is not None)
                if in_clip and rec["clip"] != gear:
                    end_clip()
                    rec["clip"], rec["path"] = gear, os.path.join(args_cli.record, f"place_{gear}.mp4")
                    clip_camera(gear)
                elif not in_clip and rec["clip"] is not None:
                    end_clip()
                    rec["clip"] = None
                want = in_clip
            grab = want and round(t / dt) % args_cli.record_every == 0
            sim.step(render=grab or (viewing and round(t / dt) % args_cli.render_every == 0))
            scene.update(dt)
            if grab:
                capture()
            state["t"] = t + dt
            if os.environ.get("GEAR_DEBUG") and phase >= 2 and round(state["t"] / dt) % 50 == 0:
                tp_, tr_ = tcp_pose()
                gp_, gr_ = gear_pose(gear)
                rel = tr_.inv().apply(gp_ - tp_) * 1000
                ax_ = tr_.inv().apply(gr_.apply([0, 0, 1]))
                print(f"DBG t={state['t']:.2f} {PHASES[phase]} gear-in-hand mm={np.round(rel, 1)} gear axis in hand={np.round(ax_, 2)} "
                      f"q={np.round(robot.data.joint_pos.torch[0, :7].cpu().numpy(), 2)} corr={np.round(state['corr'] * 1000, 1)}")
            if os.environ.get("GEAR_CONTACTS") == gear and phase == 5 and round(state["t"] / dt) % 5 == 0:
                dump_contacts(gear, state["t"], gear_pose)
            if round(state["t"] / dt) % 5 == 0:  # full force breakdown every 10 ms (at dt 2 ms)
                gf, renv, armf, pen = force_breakdown()
                FLOG.append([state["t"], phase, ORDER.index(gear)] + list(gf.ravel()) + list(renv) + list(armf.ravel())
                            + list(tau[0].cpu().numpy()) + list(pen.ravel()))
            # lateral servo: move the hand so the gear's axis lines up with the shaft axis
            # (only while the fingers hold the gear; the correction is clamped)
            nm_ = sensors[gear].data.normal_force_matrix_w.torch[0, 0]
            if state["servo"] is not None and torch.linalg.norm(nm_, dim=-1).sum().item() > 1.0:
                gp, _ = gear_pose(gear)
                err = state["servo"] - gp
                err[0] = 0.0
                c = state["corr"] + args_cli.servo * dt * err
                nc = np.linalg.norm(c)
                state["corr"] = c if nc <= args_cli.servo_max else c * args_cli.servo_max / nc

            row = [state["t"], phase, ORDER.index(gear)]
            for n in ORDER:
                s = sensors[n].data
                net = s.net_forces_w.torch[0, 0].cpu().numpy()
                fm = s.force_matrix_w.torch[0, 0].cpu().numpy()  # (2 fingers, 3) total force from each finger
                nm = s.normal_force_matrix_w.torch[0, 0].cpu().numpy()
                gp, gr = gear_pose(n)
                row += list(net) + list(fm[0]) + list(fm[1]) + [np.linalg.norm(nm[0]), np.linalg.norm(nm[1])]
                row += list(gp) + list(gr.as_rotvec())
            tp, _ = tcp_pose()
            row += list(tp) + [robot.data.joint_pos.torch[0, finger.joint_ids[0]].item()]
            log.append(row)
            if viewing:
                time.sleep(max(0.0, dt - 0.0))
            if state["t"] % 0.5 < dt:
                print(f"t={state['t']:5.2f} {PHASES[phase]:<10s} {gear} tcp_tgt={np.round(tgt, 3)} tcp={np.round(tp, 3)}")

        def move(p1, r1, T, phase, gear, settle_tol=None, settle_max=1.0):
            """Min-jerk TCP move with orientation slerp from the current target; optional wait to arrive."""
            p0, r0 = state["tgt"]
            slerp = Slerp([0, 1], Rotation.concatenate([r0, r1]))
            n = max(int(round(T / dt)), 1)
            for k in range(1, n + 1):
                s = min_jerk(k / n)
                step(p0 + s * (np.asarray(p1) - p0), slerp([s])[0], phase, gear)
            state["tgt"] = (np.asarray(p1, dtype=float), r1)
            if settle_tol is not None:
                for _ in range(int(settle_max / dt)):
                    if np.linalg.norm(tcp_pose()[0] - (np.asarray(p1) + state["corr"])) < settle_tol:
                        break
                    step(p1, r1, phase, gear)

        def jmove(q1, T, phase, gear, settle=0.5):
            """Min-jerk joint-space move of the arm (for the big reorientations), then hand back to IK."""
            q0 = robot.data.joint_pos.torch[0, arm.joint_ids].cpu().numpy()
            if args_cli.smooth_handoff and state["q_last"] is not None:
                q0 = state["q_last"]  # start from the last command, not the (sagging) measured angles: no jump
            dq = np.asarray(q1) - q0
            n = max(int(round(T / dt)), 1)
            for k in range(1, n + int(round(settle / dt)) + 1):
                u = min(k / n, 1.0)
                state["q_cmd"] = q0 + min_jerk(u) * dq
                state["qd_cmd"] = (30 * u**2 - 60 * u**3 + 30 * u**4) / T * dq
                step(state["tgt"][0], state["tgt"][1], phase, gear)
            if args_cli.smooth_handoff:
                state["q_off"] = np.asarray(q1) - robot.data.joint_pos.torch[0, arm.joint_ids].cpu().numpy()
            state["q_cmd"] = None
            state["qd_cmd"] = np.zeros(7)
            ik.reset()

        def plan(tcp, r):
            """Joint configuration for a TCP pose: the IK solution nearest the current one (with limit margin).
            Also checks the straight joint-space path: the point 40 mm past the TCP must stay off the wall."""
            hp = np.asarray(tcp) - r.apply(TCP_OFFSET)
            q_now = robot.data.joint_pos.torch[0, arm.joint_ids].cpu().numpy()
            best = None
            seeds = [q_now] + [[0, 0, 0, s4, 0, 3.0, s7] for s4 in (-2.4, -2.0, -1.6) for s7 in (-0.785, 2.356)]
            for seed in seeds:
                q, ep, ea = ik_hand(hp, r, [seed])
                m = min((q - LO).min(), (HI - q).min())
                if ep < 1e-5 and ea < 1e-4 and m > 0.1:
                    d = np.abs(q - q_now).max()
                    if best is None or d < best[2]:
                        best = (q, m, d)
            assert best is not None, f"no IK solution for TCP {tcp}"
            path = [fk_hand(q_now + u * (best[0] - q_now)) for u in np.linspace(0, 1, 50)]
            tip = np.array([p + R.apply([0, 0, 0.1034 + 0.04]) for p, R in path])
            print(f"plan: TCP {np.round(tcp, 3)} -> q {np.round(best[0], 3)} (limit margin {best[1]:.2f} rad, "
                  f"largest joint change {best[2]:.2f} rad, path: max x {tip[:, 0].max():.3f} min z {tip[:, 2].min():.3f})")
            return best[0]

        def hold(T, phase, gear):
            p, r = state["tgt"]
            for _ in range(int(round(T / dt))):
                step(p, r, phase, gear)

        p0, r0 = tcp_pose()
        state["tgt"] = (p0, r0)
        home = robot.data.default_joint_pos.torch[0, arm.joint_ids].cpu().numpy()
        events = []
        z_grip = args_cli.grip_z
        print(f"\nFranka gear insertion: drive {args_cli.drive_force} N, mu {args_cli.mu}, dt {dt * 1000:g} ms, "
              f"ke {shape.ke:g}, kd {shape.kd:g}, grip at {z_grip * 1000:.0f} mm on the gear\n")
        for name in ORDER:
            g = GEARS[name]
            gp, _ = gear_pose(name)
            grip = gp + np.array([0.0, 0.0, z_grip])
            shaft = np.array([PLATE_FACE_X, g["shaft_y"], PLATE_Z])  # shaft axis point on the plate face
            events.append((state["t"], name, "start"))
            above = grip + np.array([0, 0, 0.10])
            state["tgt"] = (above, R_PICK)
            jmove(plan(above, R_PICK), 2.5, 0, name)
            move(above, R_PICK, 0.01, 0, name, settle_tol=args_cli.above_tol)
            move(grip, R_PICK, args_cli.descend_time, 1, name, settle_tol=0.001, settle_max=2.0)
            # friction from both fingers must carry the weight: mu * drive >= m g (with the safety factor)
            drive = max(args_cli.drive_force, args_cli.grip_safety * g["mass"] * G / args_cli.mu)
            print(f"{name}: m g {g['mass'] * G:.2f} N, grip drive {drive:.1f} N")
            state["q_f"] = g["r_boss"] - drive / args_cli.finger_k
            hold(0.8, 2, name)
            move(grip + [0, 0, 0.12], R_PICK, 1.0, 3, name)
            # pre-insert: tooth face PRE_GAP in front of the round shaft tip, TCP z_grip behind the tooth face
            pre = shaft + np.array([-(PLATE_FACE_X - SHAFT_TIP_X) - SHAFT_TIP_R - PRE_GAP - z_grip, 0, 0])
            mid = np.array([0.42, g["shaft_y"], 0.40])
            move(mid, R_PICK, 1.5, 3, name)
            stage = pre - np.array([0.08, 0, 0])  # 8 cm further back, clear of the shafts and the wall
            state["tgt"] = (stage, R_INSERT)
            jmove(plan(stage, R_INSERT), args_cli.turn_time or 3.0 * SC, 4, name)
            move(pre, R_INSERT, 1.5, 4, name, settle_tol=0.001)
            t_carry0 = state["t"]
            state["servo"] = np.array([0.0, g["shaft_y"], PLATE_Z])
            hold(1.0, 4, name)  # carry: fingers vertical, gear aligned in front of the shaft
            events.append((t_carry0 + 0.5, name, "carry"))
            in_hand = z_grip
            if args_cli.seat_from_hand:  # where the gear really sits in the hand (along the shaft axis), not the planned grip
                in_hand = float(gear_pose(name)[0][0] - tcp_pose()[0][0])
                print(f"{name}: gear sits {in_hand * 1000:.2f} mm ahead of the TCP (planned {z_grip * 1000:.2f} mm)")
            seat = shaft + np.array([-in_hand + args_cli.preload, 0, 0])
            move(seat, R_INSERT, 3.0, 5, name)
            hold(0.7, 5, name)
            events.append((state["t"] - 0.3, name, "seated"))
            if args_cli.set_down:  # lower the gear onto the shaft (bore clearance) before letting go, so it does not drop
                state["servo"] = np.array([0.0, g["shaft_y"], PLATE_Z - args_cli.set_down])
                hold(0.8, 5, name)
            state["servo"] = None
            state["q_f"] = FINGER_OPEN
            hold(0.6, 6, name)
            move(seat + [-0.08, 0, 0], R_INSERT, 1.0, 7, name)
            state["corr"][:] = 0.0
            jmove(home, 2.5, 7, name)
            state["tgt"] = tcp_pose()
            events.append((state["t"], name, "done"))
        hold(2.0, 8, ORDER[-1])
        end_clip()
        report(np.array(log), events, shape)


PHASES = ["approach", "descend", "close", "lift", "carry", "insert", "release", "retract", "final"]


def report(log, events, shape):
    os.makedirs(args_cli.out, exist_ok=True)
    tag = ("" if SC == 1.0 else f"x{SC:g}_") + f"gears_{args_cli.integrator}_ke{shape.ke:g}_kd{shape.kd:g}_dt{args_cli.dt * 1000:g}ms"
    if args_cli.finger_ke is not None:
        tag += f"_fingerke{args_cli.finger_ke:g}"
    per = 3 + 3 + 3 + 2 + 3 + 3  # net, finger L, finger R, |N| L/R, pos, rotvec
    cols = ["t", "phase", "gear"]
    for n in ORDER:
        cols += [f"{n}_{c}" for c in ("net_x", "net_y", "net_z", "fL_x", "fL_y", "fL_z", "fR_x", "fR_y", "fR_z",
                                      "NL", "NR", "x", "y", "z", "rx", "ry", "rz")]
    cols += ["tcp_x", "tcp_y", "tcp_z", "finger_q"]
    np.savetxt(os.path.join(args_cli.out, f"{tag}.csv"), log, delimiter=",", header=",".join(cols), comments="")
    if FLOG:  # force breakdown: on each gear from each source (normal / friction, world frame), robot vs fixture, arm torques
        fc = ["t", "phase", "gear"]
        fc += [f"{n}_{s}_{k}{a}" for n in ORDER for s in SOURCES for k in ("N", "F") for a in "xyz"]
        fc += [f"robot_env_{k}{a}" for k in ("N", "F") for a in "xyz"]
        fc += [f"{j}_{k}" for j in ARM_DOFS for k in ("motor", "gravcomp", "contact", "bias")]
        fc += [f"panda_joint{i}_payload_ff" for i in range(1, 8)]
        fc += [f"{n}_pen_{k}" for n in ORDER for k in ("fingers", "fixture")]  # deepest overlap [m]
        np.savetxt(os.path.join(args_cli.out, f"{tag}_forces.csv"), np.array(FLOG), delimiter=",", header=",".join(fc),
                   comments="", fmt="%.5g")
    t, phase = log[:, 0], log[:, 1]

    def blk(n):
        o = 3 + ORDER.index(n) * per
        return dict(net=log[:, o:o + 3], fL=log[:, o + 3:o + 6], fR=log[:, o + 6:o + 9], NL=log[:, o + 9], NR=log[:, o + 10],
                    pos=log[:, o + 11:o + 14], rv=log[:, o + 14:o + 17])

    def ev(n, kind):
        return next(te for te, en, k in events if en == n and k == kind)

    print("\n=== carry (fingers vertical, gear held 20 mm in front of its shaft; 0.5 s window) ===")
    print(f"{'gear':<7} {'m g [N]':>8} | {'finger Fz':>9} {'err%':>6} | {'N top':>7} {'N bottom':>8} {'bot-top':>8} | {'other Fz':>8}")
    for n in ORDER:
        b, mg = blk(n), GEARS[n]["mass"] * G
        w = (t >= ev(n, "carry")) & (t < ev(n, "carry") + 0.5)
        fz = (b["fL"][w, 2] + b["fR"][w, 2]).mean()
        other = b["net"][w, 2].mean() - fz
        print(f"{n:<7} {mg:8.3f} | {fz:9.3f} {100 * (fz - mg) / mg:6.2f} | {b['NL'][w].mean():7.3f} {b['NR'][w].mean():8.3f}"
              f" {b['NR'][w].mean() - b['NL'][w].mean():8.3f} | {other:8.3f}")

    print("\n=== insertion: force from the fixture (net - fingers) on the gear ===")
    print("(sliding: tooth face more than 1 mm from the plate; seated: pushed on the plate, 0.3 s before release)")
    print(f"{'gear':<7} | {'slide peak |F|':>14} {'axial':>7} {'radial':>7} | {'seated Fx':>9} {'Fy':>7} {'Fz':>7}")
    for n in ORDER:
        b = blk(n)
        f = b["net"] - b["fL"] - b["fR"]
        mine = log[:, 2] == ORDER.index(n)
        slide = mine & (phase == 5) & (PLATE_FACE_X - b["pos"][:, 0] > 0.001)
        seat = (t >= ev(n, "seated")) & (t < ev(n, "seated") + 0.3)
        fs, fe = f[slide], f[seat].mean(0)
        if len(fs) == 0:
            fs = np.zeros((1, 3))
        print(f"{n:<7} | {np.linalg.norm(fs, axis=1).max():14.3f} {np.abs(fs[:, 0]).max():7.3f} {np.linalg.norm(fs[:, 1:], axis=1).max():7.3f} |"
              f" {fe[0]:9.3f} {fe[1]:7.3f} {fe[2]:7.3f}")

    print("\n=== final: gears hanging on the shafts (last 1 s) ===")
    w = t >= t[-1] - 1.0
    print(f"{'gear':<7} {'m g [N]':>8} | {'Fx':>7} {'Fy':>7} {'Fz':>7} {'Fz err%':>8} {'std Fz':>7} | "
          f"{'gap mm':>7} {'radial mm':>9} {'dy mm':>6} {'dz mm':>6} {'tilt deg':>8} {'spin deg':>8}")
    rows = []
    for n in ORDER:
        b, g = blk(n), GEARS[n]
        mg = g["mass"] * G
        f = b["net"][w].mean(0)
        p = b["pos"][w].mean(0)
        r = Rotation.from_rotvec(b["rv"][w][-1])
        gap = (PLATE_FACE_X - p[0]) * 1000
        dy, dz = (p[1] - g["shaft_y"]) * 1000, (p[2] - PLATE_Z) * 1000
        axis = r.apply([0, 0, 1])
        tilt = np.degrees(np.arccos(np.clip(-axis[0], -1, 1)))
        # angle about the axis vs the CAD orientation (gear x -> world +y), modulo one tooth pitch
        teeth = int(n[4:])
        cad = Rotation.from_matrix(np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], dtype=float).T)
        spin = np.degrees((cad.inv() * r).as_rotvec()[2])
        pitch = 360.0 / teeth
        spin_mod = (spin + pitch / 2) % pitch - pitch / 2
        print(f"{n:<7} {mg:8.3f} | {f[0]:7.3f} {f[1]:7.3f} {f[2]:7.3f} {100 * (f[2] - mg) / mg:8.3f} {np.std(b['net'][w, 2]):7.4f} | "
              f"{gap:7.3f} {np.hypot(dy, dz):9.3f} {dy:6.3f} {dz:6.3f} {tilt:8.3f} {spin_mod:8.3f}")
        rows.append((n, mg, *f, gap, dy, dz, tilt, spin_mod))
    print("(gap: tooth face to plate; dz < 0 is sag in the 0.5 mm bore clearance; spin: angle about the axis vs CAD, "
          "modulo one tooth pitch)")
    plot(log, events, tag, blk)


def plot(log, events, tag, blk):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = log[:, 0]
    colors = {"gear20": "tab:green", "gear40": "tab:blue", "gear60": "tab:red"}
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for n in ORDER:
        b, mg = blk(n), GEARS[n]["mass"] * G
        ax[0].plot(t, b["net"][:, 2], color=colors[n], lw=1, label=f"{n} total contact Fz")
        ax[0].axhline(mg, color=colors[n], lw=0.8, ls="--")
        fix = b["net"] - b["fL"] - b["fR"]
        ax[1].plot(t, np.linalg.norm(fix, axis=1), color=colors[n], lw=1, label=f"{n} from fixture/floor")
        ax[2].plot(t, b["NL"], color=colors[n], lw=1, label=f"{n} left/top finger")
        ax[2].plot(t, b["NR"], color=colors[n], lw=1, ls=":", label=f"{n} right/bottom finger")
    ax[0].set_ylabel("vertical contact force on gear [N]\n(dashed: m g)")
    ax[1].set_ylabel("|force from fixture + floor| [N]")
    ax[2].set_ylabel("finger normal force [N]")
    ax[2].set_xlabel("time [s]")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7, loc="upper left", ncol=3)
        for te, n, k in events:
            if k == "start":
                a.axvline(te, color="gray", lw=0.6, ls=":")
    ax[1].set_ylim(0, None)
    fig.suptitle(f"Franka gear insertion: {tag}")
    fig.tight_layout()
    path = os.path.join(args_cli.out, f"{tag}.png")
    fig.savefig(path, dpi=110)
    print(f"plot: {path}")


if __name__ == "__main__":
    main()
