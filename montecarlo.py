"""montecarlo.py -- randomized trials of vfh_plus in sim2d (20 seeds per scene type and configuration)."""
import numpy as np, sim2d, json
N = 20
configs = {"VFH+, 90 deg FOV": dict(fov=90, predict=False), "VFH+ + prediction, 90 deg": dict(fov=90, predict=True),
           "VFH+, 180 deg FOV": dict(fov=180, predict=False), "VFH+ + prediction, 180 deg": dict(fov=180, predict=True)}
out = {}
for cname, cfg in configs.items():
    for kind in ["static", "dynamic", "mixed"]:
        res = [sim2d.run(*sim2d.random_scene(s, kind), fov=np.radians(cfg["fov"]), n_rays=cfg["fov"] + 1,
                         predict=cfg["predict"]) for s in range(N)]
        ok = [r for r in res if r["success"]]
        out[(cname, kind)] = dict(success=len(ok), collided=sum(r["collided"] for r in res),
                                  stuck=sum((not r["success"]) and (not r["collided"]) for r in res),
                                  med_time=float(np.median([r["time"] for r in ok])) if ok else None)
        print(f"{cname:28s} {kind:8s} success {len(ok):2d}/{N}  collided {out[(cname,kind)]['collided']:2d}  "
              f"stuck {out[(cname,kind)]['stuck']:2d}  median time {out[(cname,kind)]['med_time']}", flush=True)
json.dump({f"{k[0]}|{k[1]}": v for k, v in out.items()}, open("montecarlo_results.json", "w"), indent=1)
 