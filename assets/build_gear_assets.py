# Builds the USD assets for the gear-on-wall test from the meshes of "Gear Assembly.step"
# (gear_assets/meshes/*.npz, exported with OpenCascade, metres, in the STEP assembly frame).
#
#   gear_assets/gear20.usda, gear40.usda, gear60.usda   one rigid body per gear
#   gear_assets/fixture.usda                             wall + base plate + 3 shafts, static colliders
#
# Gear frame: origin on the bore axis at the tooth face (the face that goes against the plate),
# z along the axis toward the boss. Teeth occupy z = 0..10 mm, the boss z = 10..20 mm.
#
# Collision is built from simple shapes, because MuJoCo collides a mesh by its convex hull (which would
# fill the bore):
#   bore   16 thin boxes forming a tube with a 5.5 mm inner radius (0.5 mm clearance on the 5 mm shaft)
#   boss   16 boxes whose outer faces sit on the boss radius (what the fingers grip)
#   teeth  24 boxes whose outer faces sit on the tooth root radius, so neighbouring gears never touch
# The STEP mesh is the visual. Mass, centre of mass and inertia come from the STEP solid (steel).
#
# Fixture frame = world: the plate's back face is on the wall at x = WALL_X, the shafts point toward
# the robot (-x). Each shaft is a capsule (rounded tip as a lead-in) whose cylinder matches the 20 mm shaft.
#
# Run from C:\IsaacLab:  uv run python gear_assets/build_gear_assets.py [--scale 2]
# --scale S multiplies every gear and fixture dimension by S (mass by S^3) and writes to gear_assets/x{S}/,
# together with params.json (masses, boss radii, shaft positions) that franka_gear_test.py --scale S reads.
# The bore clearance on the shaft stays 0.5 mm at any scale.

import argparse
import json
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

_ap = argparse.ArgumentParser()
_ap.add_argument("--scale", type=float, default=1.0)
_ap.add_argument("--small-mass", type=float, default=None,
                 help="lighter gears: pick the density so the small gear weighs this much [kg]; all gears use that density. "
                      "Written to gear_assets/x{S}_light (the steel assets stay as they are)")
_args = _ap.parse_args()
S = _args.scale

SRC = os.path.dirname(os.path.abspath(__file__))
MESHES = os.path.join(SRC, "meshes")
HERE = SRC if S == 1.0 else os.path.join(SRC, f"x{S:g}")
if _args.small_mass is not None:
    HERE = os.path.join(SRC, f"x{S:g}_light")
os.makedirs(HERE, exist_ok=True)
STEEL = 7850.0  # kg/m^3 (or the lighter density from --small-mass, set below once the meshes are loaded)

# Gears: STEP centre x [m], boss radius, tooth root radius (module 1: pitch radius - 1.25 mm)
GEARS = {
    "gear60": dict(cx=-0.030 * S, r_boss=0.0175 * S, r_root=0.02875 * S),
    "gear40": dict(cx=0.020 * S, r_boss=0.0150 * S, r_root=0.01875 * S),
    "gear20": dict(cx=0.050 * S, r_boss=0.0080 * S, r_root=0.00875 * S),
}
SHAFT_R = 0.005 * S
BORE_R = SHAFT_R + 0.0005  # collision bore radius (real bore = shaft radius); 0.5 mm clearance
WALL_THK = 0.003 * S  # radial thickness of the collision boxes
STEP_FACE_Z = 0.005 * S  # STEP z of the gears' tooth face (top of the 5 mm plate)
GEAR_LEN, TEETH_LEN = 0.020 * S, 0.010 * S

# Fixture placement in the world
WALL_X = 0.68  # wall surface (back of the plate); the Franka can point its hand at the wall only from z ~0.55 m up
PLATE_Z = 0.70  # height of the plate centre (0.70 leaves ~0.3 rad joint-limit margin while inserting)
PLATE = (0.120 * S, 0.060 * S, 0.005 * S)


def step_to_world(p):
    """STEP assembly frame -> world: plate on the wall, shafts toward -x. STEP x -> +y, y -> -z, z -> -x."""
    p = np.asarray(p)
    return np.stack([WALL_X - p[..., 2], p[..., 0], PLATE_Z - p[..., 1]], axis=-1)


# rotation part of step_to_world (columns: images of STEP x, y, z)
R_STEP_TO_WORLD = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=float)


def load(name):
    d = np.load(os.path.join(MESHES, f"{name}.npz"))
    return d["vertices"] * S, d["faces"]


def mass_props(v, f, density):
    """Volume, centre of mass and inertia tensor (about the COM) of a closed triangle mesh."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))  # 6x signed tetra volumes from the origin
    vol = vol6.sum() / 6.0
    com = ((a + b + c) * vol6[:, None]).sum(0) / (24.0 * vol)
    # second moments of each tetra (origin, a, b, c)
    s = a + b + c
    cov = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            cov[i, j] = (vol6 / 120.0 * (a[:, i] * a[:, j] + b[:, i] * b[:, j] + c[:, i] * c[:, j] + s[:, i] * s[:, j])).sum()
    cov = density * cov
    m = density * vol
    cov -= m * np.outer(com, com)  # shift to the COM
    inertia = np.trace(cov) * np.eye(3) - cov
    return abs(vol), m, com, inertia


def add_mesh(stage, path, v, f, color):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in v])
    mesh.CreateFaceVertexCountsAttr([3] * len(f))
    mesh.CreateFaceVertexIndicesAttr(f.reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return mesh


def add_box(stage, path, center, half, yaw=0.0, axis_x=False):
    """Collision box: half extents (hx, hy, hz), rotated by yaw about the frame's z axis."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(2.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if yaw:
        xf.AddRotateZOp().Set(float(np.degrees(yaw)))
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, half)))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdGeom.Imageable(cube).CreatePurposeAttr(UsdGeom.Tokens.guide)  # hidden in normal renders
    return cube


def ring(stage, parent, name, r_in, r_out, z0, z1, n):
    """n boxes around the z axis covering radii r_in..r_out; the inner (or outer) faces form a polygon."""
    t = r_out - r_in
    r_mid = 0.5 * (r_in + r_out)
    # width so that neighbouring boxes overlap at their outer edge
    w = 2.0 * r_out * np.tan(np.pi / n) * 1.05
    for k in range(n):
        a = 2 * np.pi * k / n
        add_box(stage, f"{parent}/{name}_{k:02d}", (r_mid * np.cos(a), r_mid * np.sin(a), 0.5 * (z0 + z1)),
                (0.5 * t, 0.5 * w, 0.5 * (z1 - z0)), yaw=a)


def stage_new(path, default):
    if os.path.exists(path):
        os.remove(path)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{default}")
    stage.SetDefaultPrim(root.GetPrim())
    return stage, root


def density():
    """Steel, or with --small-mass the density that makes the small gear weigh that much."""
    if _args.small_mass is None:
        return STEEL
    v, f = load("gear20_1")
    v = v - np.array([GEARS["gear20"]["cx"], 0.0, STEP_FACE_Z])
    vol = mass_props(v, f, 1.0)[0]
    return _args.small_mass / vol


def build_gear(name, cfg):
    v, f = load(f"{name}_1")
    # STEP -> gear frame: bore axis at the origin, tooth face at z = 0
    v = v - np.array([cfg["cx"], 0.0, STEP_FACE_Z])
    vol, m, com, inertia = mass_props(v, f, density())
    evals, evecs = np.linalg.eigh(inertia)
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] *= -1
    q = Gf.Matrix3d(*evecs.T.reshape(-1).tolist()).ExtractRotation().GetQuat()  # principal axes

    path = os.path.join(HERE, f"{name}.usda")
    stage, root = stage_new(path, "Gear")
    prim = root.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mapi = UsdPhysics.MassAPI.Apply(prim)
    mapi.CreateMassAttr(float(m))
    mapi.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
    mapi.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, evals)))
    mapi.CreatePrincipalAxesAttr(Gf.Quatf(q))

    UsdGeom.Xform.Define(stage, "/Gear/visual")
    add_mesh(stage, "/Gear/visual/mesh", v, f, (0.72, 0.74, 0.78))
    UsdGeom.Xform.Define(stage, "/Gear/collision")
    ring(stage, "/Gear/collision", "bore", BORE_R, BORE_R + WALL_THK, 0.0, GEAR_LEN, 16)
    # the boss ring must not reach inside the bore clearance: on the small gear r_boss - WALL_THK equals the shaft
    # radius, which made the boss rub on the shaft (about 11 N of friction while sliding on)
    ring(stage, "/Gear/collision", "boss", max(cfg["r_boss"] - WALL_THK, BORE_R), cfg["r_boss"], TEETH_LEN, GEAR_LEN, 16)
    ring(stage, "/Gear/collision", "teeth", cfg["r_root"] - WALL_THK, cfg["r_root"], 0.0, TEETH_LEN, 24)
    stage.GetRootLayer().Save()
    print(f"{name}: mass {m * 1000:.1f} g, volume {vol * 1e6:.2f} cm3, COM z {com[2] * 1000:.2f} mm -> {path}")
    return float(m)


def build_fixture():
    path = os.path.join(HERE, "fixture.usda")
    stage, root = stage_new(path, "Fixture")  # static colliders (no rigid body): fixed to the world

    # wall: 40 mm thick slab behind the plate
    wall = UsdGeom.Cube.Define(stage, "/Fixture/wall")
    wall.CreateSizeAttr(2.0)  # (same wall at every scale)
    UsdGeom.Xformable(wall).AddTranslateOp().Set(Gf.Vec3d(WALL_X + 0.02, 0.0, 0.5))
    UsdGeom.Xformable(wall).AddScaleOp().Set(Gf.Vec3f(0.02, 0.35, 0.5))
    wall.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.83, 0.78)])
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim())

    # base plate (STEP visual) + box collider
    v, f = load("base_1")
    add_mesh(stage, "/Fixture/plate", step_to_world(v), f, (0.25, 0.45, 0.75))
    add_box(stage, "/Fixture/plate_collision", (WALL_X - PLATE[2] / 2, 0.0, PLATE_Z), (PLATE[2] / 2, PLATE[0] / 2, PLATE[1] / 2))

    shafts = []
    # shafts: STEP visuals + capsules along x (the cylinder part spans the 20 mm shaft, the rounded tip
    # sticks 5 mm past it as a lead-in; the half sphere at the plate end is buried in the plate)
    for i, name in enumerate(("shaft_1", "shaft_2", "shaft_3")):
        v, f = load(name)
        add_mesh(stage, f"/Fixture/shaft{i}", step_to_world(v), f, (0.6, 0.6, 0.62))
        c = step_to_world(np.array([0.5 * (v[:, 0].min() + v[:, 0].max()), 0.0, STEP_FACE_Z + 0.010]))
        cap = UsdGeom.Capsule.Define(stage, f"/Fixture/shaft{i}_collision")
        cap.CreateAxisAttr("X")
        cap.CreateRadiusAttr(SHAFT_R)
        cap.CreateHeightAttr(GEAR_LEN)
        UsdGeom.Xformable(cap).AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        UsdGeom.Imageable(cap).CreatePurposeAttr(UsdGeom.Tokens.guide)
        shafts.append(float(c[1]))
        print(f"shaft {i}: axis at y={c[1] * 1000:.1f} mm z={c[2] * 1000:.1f} mm, tip x={(c[0] - GEAR_LEN / 2) * 1000:.1f} mm")
    stage.GetRootLayer().Save()
    print(f"fixture -> {path}")
    return shafts


if __name__ == "__main__":
    masses = {name: build_gear(name, cfg) for name, cfg in GEARS.items()}
    shafts = build_fixture()  # shaft_1..3 are under the 60T, 40T, 20T (STEP x order)
    shaft_y = dict(zip(sorted(GEARS, key=lambda n: GEARS[n]["cx"]), sorted(shafts)))
    params = dict(scale=S, wall_x=WALL_X, plate_z=PLATE_Z, plate_t=PLATE[2], shaft_len=GEAR_LEN, shaft_r=SHAFT_R,
                  gears={n: dict(mass=masses[n], r_boss=GEARS[n]["r_boss"], shaft_y=shaft_y[n]) for n in GEARS})
    with open(os.path.join(HERE, "params.json"), "w") as fh:
        json.dump(params, fh, indent=2)
    print(json.dumps(params, indent=2))
