# Franka Panda forward kinematics (Craig DH, from the Franka documentation) and a damped least squares
# IK with joint limits, for planning joint-space moves. Frame: robot base = world (robot at the origin).
import numpy as np
from scipy.spatial.transform import Rotation

A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
D = [0.333, 0, 0.316, 0, 0.384, 0, 0]
ALPHA = [0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2]
LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def _dh(a, d, alpha, th):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def fk_hand(q):
    """panda_hand pose: position, Rotation (flange +0.107 m, then -45 deg about z)."""
    T = np.eye(4)
    for i in range(7):
        T = T @ _dh(A[i], D[i], ALPHA[i], q[i])
    T = T @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.107], [0, 0, 0, 1]])
    R = Rotation.from_matrix(T[:3, :3]) * Rotation.from_euler("z", -np.pi / 4)
    return T[:3, 3], R


def ik_hand(p, R, seeds, iters=300, lam=0.05):
    """Hand pose IK from several seeds; returns (q, position error, angle error) of the best solution."""
    best = None
    for q0 in seeds:
        q = np.array(q0, dtype=float)
        for _ in range(iters):
            pc, Rc = fk_hand(q)
            err = np.concatenate([p - pc, (R * Rc.inv()).as_rotvec()])
            if np.linalg.norm(err) < 1e-7:
                break
            J = np.zeros((6, 7))
            for j in range(7):
                dq = np.zeros(7)
                dq[j] = 1e-6
                pj, Rj = fk_hand(q + dq)
                J[:3, j] = (pj - pc) / 1e-6
                J[3:, j] = (Rj * Rc.inv()).as_rotvec() / 1e-6
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), err), LO + 0.02, HI - 0.02)
        pc, Rc = fk_hand(q)
        e = (np.linalg.norm(p - pc), np.linalg.norm((R * Rc.inv()).as_rotvec()))
        if best is None or e[0] + 0.1 * e[1] < best[1] + 0.1 * best[2]:
            best = (q, *e)
    return best
