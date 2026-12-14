"""
apf.py -- plain artificial potential field (Khatib 1986) as a baseline for VFH+.
 
It reads the same RollingGrid as VFH+, so the sensing and memory are identical and only the
decision rule differs. No escape behaviour: it is meant to show where a pure potential field
fails (local minima, oscillation, narrow gaps).
 
    F_att = k_att * unit(goal - p) * min(1, |goal - p| / d_sat)          (conic, saturated)
    F_rep = sum over occupied cells q within rho0 of
            eta * (c_q / c_max) * (1/rho - 1/rho0) / rho^2 * unit(p - q),   rho = |p - q| - r_robot - safety
Force -> unicycle: turn toward the force, drive forward in proportion to its strength.
"""
from dataclasses import dataclass
import numpy as np
from vfh_plus import RollingGrid, wrap
 
 
@dataclass
class APFParams:
    k_att: float = 1.0
    d_sat: float = 1.0          # m, attraction ramps down inside this distance of the goal
    eta: float = 0.1            # repulsion gain (tuned on the fixed 2-D scenes A-D)
    rho0: float = 1.0           # m, influence distance (clearance)
    c_occ: float = 3.0          # certainty needed for a cell to repel
    robot_r: float = 0.15       # m  -- SET from Thimble's USD
    safety: float = 0.10        # m
    rho_floor: float = 0.05     # m, clamp so repulsion stays finite at contact
    f_max: float = 5.0          # cap on |F_rep|
    v_max: float = 0.4
    w_max: float = 1.5
    k_w: float = 2.0
    goal_tol: float = 0.2
 
 
class PotentialField:
    def __init__(self, p: APFParams = APFParams()):
        self.p = p
        self.debug = {}
 
    def force(self, grid: RollingGrid, pose, goal, extra_pts=None):
        p = self.p
        x, y, _ = pose
        g = np.asarray(goal[:2], float) - np.array([x, y])
        dist = np.linalg.norm(g)
        f_att = p.k_att * g / max(dist, 1e-9) * min(1.0, dist / p.d_sat)
        X, Y = grid.cell_centres()
        dx, dy = x - X, y - Y                                   # from obstacle to robot
        d = np.hypot(dx, dy)
        rho = np.maximum(d - p.robot_r - p.safety, p.rho_floor)
        sel = (grid.c >= p.c_occ) & (rho < p.rho0)
        w = grid.c[sel] / grid.c_max
        if extra_pts is not None and len(extra_pts):           # optional, for symmetry with VFH+
            ex, ey = x - extra_pts[:, 0], y - extra_pts[:, 1]
            ed = np.hypot(ex, ey)
            er = np.maximum(ed - p.robot_r - p.safety, p.rho_floor)
            k = er < p.rho0
            dx = np.concatenate([dx[sel], ex[k]]); dy = np.concatenate([dy[sel], ey[k]])
            d = np.concatenate([d[sel], ed[k]]); rho = np.concatenate([rho[sel], er[k]])
            w = np.concatenate([w, np.full(k.sum(), 0.8)])
        else:
            dx, dy, d, rho = dx[sel], dy[sel], d[sel], rho[sel]
        mag = p.eta * w * (1 / rho - 1 / p.rho0) / rho**2
        f_rep = np.array([np.sum(mag * dx / np.maximum(d, 1e-9)), np.sum(mag * dy / np.maximum(d, 1e-9))])
        n = np.linalg.norm(f_rep)
        if n > p.f_max:
            f_rep *= p.f_max / n
        self.debug = dict(f_att=f_att, f_rep=f_rep)
        return f_att + f_rep, dist
 
    def step(self, grid: RollingGrid, pose, goal, extra_pts=None):
        p = self.p
        F, dist = self.force(grid, pose, goal, extra_pts)
        if dist < p.goal_tol:
            return 0.0, 0.0, True
        e = float(wrap(np.arctan2(F[1], F[0]) - pose[2]))
        w = float(np.clip(p.k_w * e, -p.w_max, p.w_max))
        v = p.v_max * max(0.0, np.cos(e)) * min(1.0, np.linalg.norm(F))
        if abs(e) > np.radians(60):
            v = 0.0
        v = min(v, 0.8 * dist)
        return float(v), w, False
 