"""
experiments_2d.py -- 2-D comparison of the three planners and a depth-noise sweep.
 
    python experiments_2d.py fixed     # scenes A-D, all three planners -> planners_2d.png, fixed_scenes.csv
    python experiments_2d.py random    # 20 seeds x {static, dynamic, mixed} x 3 planners -> random_planners.csv
    python experiments_2d.py noise     # VFH+ with prediction, 20 seeds x 3 kinds x 5 noise levels -> noise_sweep.csv
Same seeds for every planner and noise level (paired comparison).
"""
import sys, csv, itertools, os
import numpy as np
from multiprocessing import Pool
import sim2d
from vfh_plus import DepthNoise
 
PLANNERS = {"APF (plain potential field)": dict(planner="apf", predict=False),
            "VFH+ (plain)": dict(planner="vfh", predict=False),
            "VFH+ + prediction": dict(planner="vfh", predict=True)}
SIGMAS = [0.0, 0.1, 0.25, 0.5, 1.0]          # disparity noise, px
FX, BASELINE = 160.0, 0.06                    # 320 px wide, 90 deg FOV; illustrative baseline
 
 
def outcome(r):
    return "success" if r["success"] else ("collision" if r["collided"] else "stuck/timeout")
 
 
def job(args):
    kind, seed, pname, sigma = args
    cfg = PLANNERS[pname]
    noise = DepthNoise(sigma_disp=sigma, fx=FX, baseline=BASELINE, seed=seed) if sigma is not None else None
    r = sim2d.run(*sim2d.random_scene(seed, kind), planner=cfg["planner"], predict=cfg["predict"], noise=noise)
    return dict(kind=kind, seed=seed, planner=pname, sigma_disp=sigma, outcome=outcome(r), time=r["time"],
                length=r["length"], min_clear=r["min_clear"])
 
 
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 2), round(c + h, 2)
 
 
def summarise(rows, keys):
    out = []
    for k, grp in itertools.groupby(sorted(rows, key=lambda r: [str(r[x]) for x in keys]),
                                    key=lambda r: tuple(r[x] for x in keys)):
        grp = list(grp)
        s = sum(g["outcome"] == "success" for g in grp)
        out.append(dict(zip(keys, k), n=len(grp), success=s,
                        collision=sum(g["outcome"] == "collision" for g in grp),
                        stuck=sum(g["outcome"] == "stuck/timeout" for g in grp),
                        ci95=wilson(s, len(grp))))
    return out
 
 
def save(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
 
 
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fixed"
    if mode == "fixed":
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        rows, logs = [], {}
        fig, axs = plt.subplots(3, 4, figsize=(16, 9.5))
        for i, (pname, cfg) in enumerate(PLANNERS.items()):
            for j, (sname, (obs, s, g)) in enumerate(sim2d.scenes().items()):
                obs, s, g = sim2d.scenes()[sname]
                r = sim2d.run(obs, s, g, planner=cfg["planner"], predict=cfg["predict"])
                logs[(pname, sname)] = r
                rows.append(dict(planner=pname, scene=sname, outcome=outcome(r), time=r["time"],
                                 length=r["length"], min_clear=r["min_clear"]))
                ax = axs[i, j]
                for ob in obs:
                    if isinstance(ob, sim2d.Circle):
                        if ob.path is not None:
                            ax.plot(*np.array(ob.path).T, ":", color="0.6", lw=1)
                            ax.add_patch(plt.Circle(ob.c0, ob.r, fc="none", ec="tab:orange", ls="--"))
                        else:
                            ax.add_patch(plt.Circle(ob.c, ob.r, fc="0.75", ec="0.3"))
                    else:
                        ax.add_patch(plt.Rectangle(ob.lo, *(ob.hi - ob.lo), fc="0.75", ec="0.3"))
                ax.plot(*r["traj"][:, :2].T, color="tab:blue", lw=1.8)
                ax.plot(0, 0, "ko", ms=4); ax.plot(*g, "g*", ms=11)
                ax.set_aspect("equal"); ax.set_xlim(-0.5, 9); ax.set_ylim(-2.6, 2.6); ax.grid(alpha=0.3)
                ax.tick_params(labelsize=7)
                ax.set_title(f"{outcome(r)}, {r['time']} s", fontsize=9)
                if j == 0:
                    ax.set_ylabel(pname, fontsize=10)
                if i == 0:
                    ax.annotate(sname, (0.5, 1.22), xycoords="axes fraction", ha="center", fontsize=11)
        fig.tight_layout()
        fig.savefig("planners_2d.png", dpi=110)
        os.makedirs("runs2d/fixed_logs", exist_ok=True)
        for (pname, sname), r in logs.items():
            tag = {"APF (plain potential field)": "APF", "VFH+ (plain)": "VFHplain", "VFH+ + prediction": "VFHpred"}[pname]
            sim2d.save_log_csv(r, f"runs2d/fixed_logs/sim2d_{tag}_scene{sname[0]}_{sim2d.stamp()}_log.csv")
        save(rows, "fixed_scenes.csv")
        for r in rows:
            print(r)
    elif mode == "random":
        jobs = [(k, s, p, None) for p in PLANNERS for k in ["static", "dynamic", "mixed"] for s in range(20)]
        with Pool(2) as pool:
            rows = pool.map(job, jobs)
        save(rows, "random_planners.csv")
        for r in summarise(rows, ["planner", "kind"]):
            print(r)
    elif mode == "noise":
        jobs = [(k, s, "VFH+ + prediction", sg) for sg in SIGMAS for k in ["static", "dynamic", "mixed"] for s in range(20)]
        with Pool(2) as pool:
            rows = pool.map(job, jobs)
        save(rows, "noise_sweep.csv")
        for r in summarise(rows, ["sigma_disp", "kind"]):
            print(r)
 