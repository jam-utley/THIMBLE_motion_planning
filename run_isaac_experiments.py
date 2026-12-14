"""
run_isaac_experiments.py -- run the Isaac Sim planners in the same layout as experiments_2d.py,
then merge the results into CSVs with the same columns, so 2-D and 3-D results line up row for row.
 
Run with your normal Python (it launches Isaac Sim's python.sh once per session):
 
    python3 run_isaac_experiments.py fixed  --isaac ~/isaacsim/python.sh   # scenes A-D x 3 planners      (3 sessions)
    python3 run_isaac_experiments.py random --isaac ~/isaacsim/python.sh   # 20 seeds x 3 kinds x 3 planners (9 sessions)
    python3 run_isaac_experiments.py noise  --isaac ~/isaacsim/python.sh   # VFH+ pred, 20 seeds x 3 kinds x 5 noise levels (15 sessions)
    python3 run_isaac_experiments.py merge   --batch runs/batch_<mode>_<stamp>   # rebuild the CSVs only
    python3 run_isaac_experiments.py compare --batch runs/batch_<mode>_<stamp>   # 2-D vs 3-D, seed by seed
 
Subsets: --planners APF VFHplain VFHpred, --kinds static dynamic mixed, --seeds 0 1 2, --sigmas 0 0.25
Video is off for random/noise batches (add --video to keep it); fixed runs always record video.
 
Outputs in runs/batch_<mode>_<stamp>/:
    one sub-folder per Isaac Sim session (videos, per-tick logs, summary, config), a console log per session,
    and isaac_fixed_scenes.csv / isaac_random_planners.csv / isaac_noise_sweep.csv, matching
    fixed_scenes.csv / random_planners.csv / noise_sweep.csv from experiments_2d.py.
"""
import argparse
import csv
import datetime as dt
import glob
import os
import subprocess
import sys
 
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = {"APF": "thimble_apf_isaac.py", "VFHplain": "thimble_vfh_plain_isaac.py", "VFHpred": "thimble_vfh_isaac.py"}
NAMES = {"APF": "APF (plain potential field)", "VFHplain": "VFH+ (plain)", "VFHpred": "VFH+ + prediction"}
KINDS = ["static", "dynamic", "mixed"]
SIGMAS = [0.0, 0.1, 0.25, 0.5, 1.0]      # same as experiments_2d.SIGMAS
D_MAX = 64.0                             # experiments_2d's DepthNoise default -> Z_min = fx*B/64
OUT_FILES = {"fixed": "isaac_fixed_scenes.csv", "random": "isaac_random_planners.csv",
             "noise": "isaac_noise_sweep.csv"}
REF_2D = {"fixed": "fixed_scenes.csv", "random": "random_planners.csv", "noise": "noise_sweep.csv"}
 
 
def sessions(a):
    """One Isaac Sim session per (planner, kind, noise level); each runs all its seeds side by side."""
    seeds = [str(s) for s in a.seeds]
    common = ["--headless"] + ([] if (a.video or a.mode == "fixed") else ["--no-video"])
    jobs = []
    if a.mode == "fixed":
        for p in a.planners:
            jobs.append((p, f"{p}_fixed", common))
    elif a.mode == "random":
        for p in a.planners:
            for k in a.kinds:
                jobs.append((p, f"{p}_{k}", common + ["--kind", k, "--seeds", *seeds]))
    elif a.mode == "noise":
        for s in a.sigmas:
            for k in a.kinds:
                jobs.append(("VFHpred", f"VFHpred_{k}_sigma{s}",
                             common + ["--kind", k, "--seeds", *seeds, "--sigma-disp", str(s), "--d-max", str(D_MAX)]))
    return jobs
 
 
def run_batch(a):
    batch = os.path.join(a.out, f"batch_{a.mode}_{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(batch, exist_ok=True)
    jobs = sessions(a)
    for i, (planner, tag, extra) in enumerate(jobs, 1):
        cmd = [*a.isaac.split(), os.path.join(HERE, SCRIPTS[planner]), *extra, "--out", os.path.join(batch, tag)]
        print(f"[{i}/{len(jobs)}] {' '.join(cmd)}", flush=True)
        with open(os.path.join(batch, f"{tag}_console.log"), "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE).returncode
        if rc != 0:
            print(f"    exit code {rc}; see {tag}_console.log", flush=True)
    merge(batch, a.mode)
    return batch
 
 
def merge(batch, mode):
    """Collect every session summary into one CSV with experiments_2d.py's columns."""
    rows = []
    for path in sorted(glob.glob(os.path.join(batch, "**", "*_summary_*.csv"), recursive=True)):
        with open(path) as f:
            for r in csv.DictReader(f):
                name = NAMES.get(r["planner"], r["planner"])
                if mode == "fixed":
                    rows.append(dict(planner=name, scene=r["scene"], outcome=r["outcome"], time=r["time"],
                                     length=r["path_length"], min_clear=r["min_clearance"]))
                else:
                    rows.append(dict(kind=r["kind"], seed=int(r["seed"]), planner=name,
                                     sigma_disp=float(r["sigma_disp"]) if mode == "noise" else None,
                                     outcome=r["outcome"], time=r["time"], length=r["path_length"],
                                     min_clear=r["min_clearance"]))
    if not rows:
        print(f"no summaries found under {batch}")
        return []
    out = os.path.join(batch, OUT_FILES[mode])
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"merged {len(rows)} runs -> {out}")
    if mode != "fixed":
        sys.path.insert(0, HERE)
        from experiments_2d import summarise
        for s in summarise(rows, ["planner", "kind"] if mode == "random" else ["sigma_disp", "kind"]):
            print(s)
    return rows
 
 
def compare(batch, mode, ref_dir):
    """Seed-by-seed agreement between the 2-D bench and Isaac Sim (a sim-to-sim cross-check)."""
    ref = os.path.join(ref_dir, REF_2D[mode])
    out = os.path.join(batch, OUT_FILES[mode])
    if not (os.path.exists(ref) and os.path.exists(out)):
        print(f"need both {ref} and {out}")
        return
    key = (lambda r: (r["planner"], r["scene"])) if mode == "fixed" else \
          (lambda r: (r["planner"], r["kind"], str(int(float(r["seed"]))),
                      "" if r.get("sigma_disp") in (None, "", "None") else str(float(r["sigma_disp"]))))
    two = {key(r): r["outcome"] == "success" for r in csv.DictReader(open(ref))}
    three = {key(r): r["outcome"] == "success" for r in csv.DictReader(open(out))}
    both = sorted(set(two) & set(three))
    if not both:
        print("no matching runs (check planners / kinds / seeds / sigmas)")
        return
    n = len(both)
    s2 = sum(two[k] for k in both); s3 = sum(three[k] for k in both)
    only2 = sum(two[k] and not three[k] for k in both); only3 = sum(three[k] and not two[k] for k in both)
    print(f"{n} paired runs: success 2-D {s2}/{n}, Isaac Sim {s3}/{n}; agree on {n - only2 - only3}/{n}")
    print(f"  succeeded only in 2-D: {only2}   only in Isaac Sim: {only3}   (McNemar's test uses these two counts)")
    try:
        from scipy.stats import binomtest
        if only2 + only3:
            print(f"  exact McNemar p = {binomtest(only2, only2 + only3, 0.5).pvalue:.3g}")
    except ImportError:
        pass
    for k in both:
        if two[k] != three[k]:
            print(f"  differs: {k}  2-D={'success' if two[k] else 'fail'}  3-D={'success' if three[k] else 'fail'}")
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fixed", "random", "noise", "merge", "compare"])
    ap.add_argument("--isaac", default=os.path.expanduser("~/isaacsim/python.sh"),
                    help="Isaac Sim's python.sh (may include extra words, e.g. 'python3' for a dry run)")
    ap.add_argument("--planners", nargs="+", default=list(SCRIPTS), choices=list(SCRIPTS))
    ap.add_argument("--kinds", nargs="+", default=KINDS, choices=KINDS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    ap.add_argument("--sigmas", nargs="+", type=float, default=SIGMAS)
    ap.add_argument("--video", action="store_true", help="record video in random/noise batches too")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--batch", help="existing batch folder (merge / compare)")
    ap.add_argument("--of", choices=["fixed", "random", "noise"], help="batch type for merge/compare (else from folder name)")
    ap.add_argument("--ref", default=HERE, help="folder holding experiments_2d.py's CSVs (compare)")
    a = ap.parse_args()
    if a.mode in ("merge", "compare"):
        kind = a.of or os.path.basename(os.path.normpath(a.batch)).split("_")[1]
        if a.mode == "merge":
            merge(a.batch, kind)
        else:
            compare(a.batch, kind, a.ref)
    else:
        b = run_batch(a)
        print(f"done: {b}\nnext: python3 {os.path.basename(__file__)} compare --batch {b}")
 