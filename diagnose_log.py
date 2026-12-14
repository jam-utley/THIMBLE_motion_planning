"""
diagnose_log.py -- find where and against what a logged run first collided.
 
    python3 diagnose_log.py <..._log.csv> --scene A                 # fixed scenes A-D
    python3 diagnose_log.py <..._log.csv> --kind mixed --seed 3     # random scenes
 
Works on 2-D (sim2d.py) and Isaac Sim logs (same columns). Rebuilds the scene from sim2d.py, replays
the movers to each logged time, and reports the first tick with negative clearance: position, distance
to the goal, turn rate, the obstacle responsible and, for Isaac Sim logs, the scan errors around it.
Positions in Isaac Sim logs include the scene's side-by-side offset; pass --offset-y if it isn't 0
(scene index x 15 m; e.g. scene B of a fixed run = 15, seed index 3 of a random run = 45).
"""
import argparse, csv
import numpy as np
import sim2d
 
ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--scene", choices=list("ABCD"))
ap.add_argument("--kind", choices=["static", "dynamic", "mixed"])
ap.add_argument("--seed", type=int)
ap.add_argument("--offset-y", type=float, default=0.0)
ap.add_argument("--robot-r", type=float, default=0.15)
a = ap.parse_args()
 
if a.scene:
    obs, start, goal = {k[0]: v for k, v in sim2d.scenes().items()}[a.scene]
else:
    obs, start, goal = sim2d.random_scene(a.seed, a.kind)
rows = list(csv.DictReader(open(a.log)))
hit = next((r for r in rows if float(r["clearance"]) < 0), None)
if hit is None:
    print(f"no negative clearance in {len(rows)} ticks (min {min(float(r['clearance']) for r in rows):.3f} m)")
    raise SystemExit
t = float(hit["t"])
p = np.array([float(hit["x"]), float(hit["y"]) - a.offset_y])
for ob in obs:
    if isinstance(ob, sim2d.Circle):
        ob.move(t)
dists = []
for i, ob in enumerate(obs):
    if isinstance(ob, sim2d.Circle):
        d = np.linalg.norm(p - ob.c) - ob.r
        desc = f"{'moving' if ob.path is not None else 'static'} cylinder r={ob.r} at ({ob.c[0]:.2f}, {ob.c[1]:.2f})"
    else:
        d = np.linalg.norm(p - np.clip(p, ob.lo, ob.hi))
        desc = f"box {tuple(ob.lo)}-{tuple(ob.hi)}"
    dists.append((d - a.robot_r, i, desc))
dists.sort()
print(f"first collision at t = {t:.1f} s, Thimble at ({p[0]:.2f}, {p[1]:.2f}), heading {np.degrees(float(hit['theta'])):.0f} deg")
print(f"  distance to goal {np.linalg.norm(p - goal[:2]):.2f} m   v = {float(hit['v']):.2f} m/s   omega = {float(hit['omega']):.2f} rad/s")
print(f"  obstacle: #{dists[0][1]} {dists[0][2]}, clearance {dists[0][0]:+.3f} m")
if "scan_err_now" in hit:
    win = [r for r in rows if abs(float(r["t"]) - t) <= 1.0]
    en = np.nanmedian([float(r["scan_err_now"]) for r in win]); ep = np.nanmedian([float(r["scan_err_prev"]) for r in win])
    print(f"  scan error within 1 s: vs current pose {en:.3f} m, vs previous pose {ep:.3f} m"
          + ("  -> depth looks one tick stale" if ep < en else ""))
last = rows[-1]
print(f"run ended at t = {float(last['t']):.1f} s, {np.linalg.norm(np.array([float(last['x']), float(last['y']) - a.offset_y]) - goal[:2]):.2f} m from the goal")
 