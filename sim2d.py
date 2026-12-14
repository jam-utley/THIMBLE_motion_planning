"""
sim2d.py -- 2-D test bench for vfh_plus.py (no Isaac Sim needed).
 
A kinematic unicycle with a forward-facing 'camera' (a fan of rays limited to the camera FOV and
depth range) drives from a known start to a known goal among static and moving obstacles.
Use it to tune VFH+ before moving to Isaac Sim.
 
    python sim2d.py [--planner vfh|apf] [--no-predict] [--sigma-disp 0.25]
        runs scenes A-D and writes, to runs2d/sim2d_<planner>_<stamp>/:
          per-scene trajectory logs (same columns as the Isaac Sim logs), a summary CSV, and a figure
"""
import csv
import datetime
import os
import numpy as np
from vfh_plus import VFHPlus, VFHParams, RollingGrid, MoverPredictor, DepthNoise, wrap
from apf import PotentialField, APFParams
 
 
class Circle:
    def __init__(self, c, r, path=None, speed=0.0, t0=0.0):
        self.c0, self.r, self.path, self.speed, self.t0 = np.array(c, float), r, path, speed, t0
        self.c = self.c0.copy()
 
    def move(self, t):
        if self.path is None:
            return
        a, b = np.array(self.path[0], float), np.array(self.path[1], float)
        L = np.linalg.norm(b - a)
        s = (self.speed * (t + self.t0)) % (2 * L)                     # ping-pong between a and b
        s = s if s <= L else 2 * L - s
        self.c = a + (b - a) * s / L
 
 
class Box:
    def __init__(self, lo, hi):
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)
 
 
def ray_hit(o, d, obs, max_r):
    best = np.inf
    for ob in obs:
        if isinstance(ob, Circle):
            oc = o - ob.c
            b = oc @ d
            disc = b * b - (oc @ oc - ob.r ** 2)
            if disc >= 0:
                t = -b - np.sqrt(disc)
                if 0 < t < best:
                    best = t
        else:                                               # slab test for AABB
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (ob.lo - o) / d, (ob.hi - o) / d
            tmin, tmax = np.nanmax(np.minimum(t1, t2)), np.nanmin(np.maximum(t1, t2))
            if tmax >= max(tmin, 0) and 0 < tmin < best:
                best = tmin
    return best if best <= max_r else np.inf
 
 
def cast_rays(pose, angles, obs, max_r):
    """Vectorised fan of rays from the robot (the simulated depth camera, already collapsed to 2-D)."""
    o = pose[:2]
    D = np.stack([np.cos(pose[2] + angles), np.sin(pose[2] + angles)], 1)
    best = np.full(len(angles), np.inf)
    for ob in obs:
        if isinstance(ob, Circle):
            oc = o - ob.c
            b = D @ oc
            disc = b * b - (oc @ oc - ob.r ** 2)
            t = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (ob.lo - o) / D, (ob.hi - o) / D
            tmin = np.nanmax(np.minimum(t1, t2), 1); tmax = np.nanmin(np.maximum(t1, t2), 1)
            t = np.where(tmax >= np.maximum(tmin, 0), tmin, np.inf)
        t = np.where(t > 0, t, np.inf)
        best = np.minimum(best, t)
    best[best > max_r] = np.inf
    return best
 
 
def clearance(p, obs, robot_r):
    d = np.inf
    for ob in obs:
        if isinstance(ob, Circle):
            d = min(d, np.linalg.norm(p - ob.c) - ob.r)
        else:
            q = np.clip(p, ob.lo, ob.hi)
            d = min(d, np.linalg.norm(p - q))
    return d - robot_r
 
 
def run(obs, start, goal, params=VFHParams(), fov=np.radians(90), n_rays=91,
        min_range=0.0, max_range=4.0, dt=0.1, t_max=90.0, predict=False, planner='vfh', noise=None, apf_params=None):
    """planner: 'vfh' (VFH+) or 'apf' (plain potential field). noise: a DepthNoise or None."""
    grid = RollingGrid()
    planner = VFHPlus(params) if planner == 'vfh' else PotentialField(apf_params or APFParams(robot_r=params.robot_r))
    pred = MoverPredictor() if predict else None
    pose = np.array(start, float)
    traj, t, collided, min_clear = [pose.copy()], 0.0, False, np.inf
    log = []                                                # per control tick, same columns as Isaac Sim
    angles = np.linspace(-fov / 2, fov / 2, n_rays)
    while t < t_max:
        for ob in obs:
            if isinstance(ob, Circle):
                ob.move(t)
        ranges = cast_rays(pose, angles, obs, max_range)
        if noise is not None:
            ranges = noise.apply_ranges(angles, ranges)
            ranges[np.isfinite(ranges) & (ranges > max_range)] = np.inf
        ranges[ranges < min_range] = np.nan                 # stereo minimum depth -> unknown
        grid.update(pose, angles, ranges, max_range, dt)
        extra = None
        if pred is not None:
            pred.update(pose, angles, ranges, t, dt)
            extra = pred.virtual_points()
        v, w, done = planner.step(grid, pose, goal, extra)
        log.append([datetime.datetime.now().isoformat(timespec="milliseconds"), round(t, 2), *np.round(pose, 4),
                    round(v, 4), round(w, 4), round(float(clearance(pose[:2], obs, params.robot_r)), 4)])
        if done:
            break
        pose = pose + dt * np.array([v * np.cos(pose[2]), v * np.sin(pose[2]), w])
        pose[2] = wrap(pose[2])
        t += dt
        traj.append(pose.copy())
        cl = clearance(pose[:2], obs, params.robot_r)
        min_clear = min(min_clear, cl)
        collided |= cl < 0
    traj = np.array(traj)
    success = np.hypot(*(traj[-1, :2] - goal[:2])) < params.goal_tol + 0.05 and not collided and t < t_max
    return dict(success=bool(success), collided=bool(collided), time=round(t, 1),
                length=round(float(np.sum(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1))), 2),
                min_clear=round(float(min_clear), 3), traj=traj, log=log)
 
 
LOG_COLUMNS = ["wall_time", "t", "x", "y", "theta", "v", "omega", "clearance"]
 
 
def stamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
 
 
def save_log_csv(result, path):
    """Per-tick trajectory log, same columns as thimble_isaac_common.py writes."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLUMNS)
        w.writerows(result["log"])
 
 
def save_summary_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
 
 
def outcome(r):
    return "success" if r["success"] else ("collision" if r["collided"] else "stuck/timeout")
 
 
def scenes():
    S, G = (0.0, 0.0, 0.0), np.array([8.0, 0.0])
    static = lambda: [Circle((2.0, 0.1), 0.35), Circle((3.6, -0.7), 0.4), Circle((4.2, 0.8), 0.3),
                      Box((5.5, -0.4), (6.0, 0.5)), Circle((6.8, -0.9), 0.3)]
    movers = lambda: [Circle((2.5, -2.0), 0.25, path=[(2.5, -2.0), (2.5, 2.0)], speed=0.35),
                      Circle((4.5, 2.0), 0.25, path=[(4.5, 2.0), (4.5, -2.0)], speed=0.30),
                      Circle((6.5, -2.0), 0.25, path=[(6.5, -2.0), (6.5, 2.0)], speed=0.40)]
    u_trap = [Box((4.0, -1.5), (4.2, 1.5)), Box((2.5, 1.3), (4.2, 1.5)), Box((2.5, -1.5), (4.2, -1.3))]
    return {"A: static clutter": (static(), S, G),
            "B: dynamic crossers": (movers(), S, G),
            "C: static + dynamic": (static() + movers(), S, G),
            "D: U-trap (expected to fail)": (u_trap, S, G)}
 
 
def random_scene(seed, kind):
    """kind in {'static', 'dynamic', 'mixed'}; start (0,0) facing +x, goal (8,0)."""
    rng = np.random.default_rng(seed)
    obs = []
    if kind in ("static", "mixed"):
        while len(obs) < 6:
            c, r = rng.uniform([1.5, -1.6], [6.8, 1.6]), rng.uniform(0.2, 0.4)
            if all(np.linalg.norm(c - o.c) > r + o.r + 0.45 for o in obs):
                obs.append(Circle(c, r))
    if kind in ("dynamic", "mixed"):
        for x in rng.uniform([1.8, 3.6, 5.4], [2.8, 4.6, 6.6]):
            sp = rng.uniform(0.2, 0.4)
            obs.append(Circle((x, -2.0), 0.25, path=[(x, -2.0), (x, 2.0)], speed=sp, t0=rng.uniform(0, 8 / sp)))
    return obs, (0.0, 0.0, 0.0), np.array([8.0, 0.0])
 
 
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["vfh", "apf"], default="vfh")
    ap.add_argument("--no-predict", action="store_true", help="plain VFH+ (no moving-obstacle prediction)")
    ap.add_argument("--sigma-disp", type=float, default=0.0)
    ap.add_argument("--out", default="runs2d")
    a = ap.parse_args()
    predict = a.planner == "vfh" and not a.no_predict
    label = "APF" if a.planner == "apf" else ("VFHpred" if predict else "VFHplain")
    noise = None
    if a.sigma_disp > 0:
        from vfh_plus import DepthNoise
        noise = DepthNoise(sigma_disp=a.sigma_disp, fx=160.0, baseline=0.06)
    run_stamp = stamp()
    out_dir = os.path.join(a.out, f"sim2d_{label}_{run_stamp}")
    os.makedirs(out_dir, exist_ok=True)
    results, summary = {}, []
    for name, (obs, s, g) in scenes().items():
        r = run(obs, s, g, predict=predict, planner=a.planner, noise=noise)
        results[name] = (r, obs, g)
        sid, sc_stamp = name[0], stamp()
        log_name = f"sim2d_{label}_scene{sid}_{sc_stamp}_log.csv"
        save_log_csv(r, os.path.join(out_dir, log_name))
        summary.append(dict(planner=label, scene=name, outcome=outcome(r), time=r["time"],
                            path_length=r["length"], min_clearance=r["min_clear"], sigma_disp=a.sigma_disp,
                            log=log_name, started=sc_stamp))
        print(f"{name:32s} {outcome(r):14s} time={r['time']:5.1f}s length={r['length']:5.2f}m "
              f"min_clear={r['min_clear']:.3f}m")
    save_summary_csv(summary, os.path.join(out_dir, f"sim2d_{label}_summary_{stamp()}.csv"))
    print(f"CSVs written to {out_dir}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
        for ax, (name, (r, obs, g)) in zip(axs.ravel(), results.items()):
            for ob in obs:
                if isinstance(ob, Circle):
                    if ob.path is not None:
                        ax.plot(*np.array(ob.path).T, ":", color="0.6", lw=1)
                        ax.add_patch(plt.Circle(ob.c0, ob.r, fc="none", ec="tab:orange", ls="--"))
                    else:
                        ax.add_patch(plt.Circle(ob.c, ob.r, fc="0.75", ec="0.3"))
                else:
                    ax.add_patch(plt.Rectangle(ob.lo, *(ob.hi - ob.lo), fc="0.75", ec="0.3"))
            ax.plot(*r["traj"][:, :2].T, color="tab:blue", lw=2)
            ax.plot(0, 0, "ko"); ax.plot(*g, "g*", ms=14)
            outcome = "reached goal" if r["success"] else ("COLLISION" if r["collided"] else "stuck / timed out")
            ax.set_title(f"{name}\n{outcome}, t={r['time']} s, path {r['length']} m", fontsize=10)
            ax.set_aspect("equal"); ax.set_xlim(-0.5, 9); ax.set_ylim(-2.6, 2.6); ax.grid(alpha=0.3)
        fig.suptitle(f"{label}, 90 deg camera FOV  (dashed orange = mover start, dotted = mover track)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"sim2d_{label}_{run_stamp}.png"), dpi=130)
    except ImportError:
        pass
 