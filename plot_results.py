"""
plot_results.py -- figures for Thimble's planner runs (2-D or Isaac Sim), from summaries and per-run logs.
 
    python3 plot_results.py fixed  <summary.csv or folder> [--logs <folder>] [--ref2d fixed_scenes.csv]
    python3 plot_results.py random <isaac_random_planners.csv or random_planners.csv> [--ref2d random_planners.csv]
    python3 plot_results.py noise  <isaac_noise_sweep.csv or noise_sweep.csv>        [--ref2d noise_sweep.csv]
 
fixed  -> outcomes_fixed.png      planner x scene outcome matrix (+ 2-D outcome for comparison)
          trajectories_fixed.png  each scene's map with every planner's path and first-contact points  (needs logs)
          clearance_fixed.png     clearance vs time per scene, contact line at 0                      (needs logs)
random -> success_random.png      success rate per planner and scene kind, Wilson 95% intervals
noise  -> success_noise.png       success rate vs disparity noise, per scene kind, Wilson 95% intervals
 
Summaries say WHAT happened; the per-run logs say WHERE and WHY, so the trajectory and clearance
figures read the logs (found by the file names in the summary's `log` column, searched under --logs).
"""
import argparse
import csv
import glob
import os
import sys
 
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim2d  # noqa: E402
 
# Reference palette (dataviz skill): categorical slots in fixed order, status colours reserved for outcomes
SERIES = {"APF": "#257de0", "VFHplain": "#f47230", "VFHpred": "#00b894"}
NAMES = {"APF": "APF (plain potential field)", "VFHplain": "VFH+ (plain)", "VFHpred": "VFH+ w/ prediction"}
LONG_TO_SHORT = {v: k for k, v in NAMES.items()}
STATUS = {"success": "#0aac23", "collision": "#dc3c3d", "stuck/timeout": "#fbb315"}
ICON = {"success": "✓ success", "collision": "✗ collision", "stuck/timeout": "– stuck"}
INK, INK2, GRID = "#2D3436", "#636E72", "#FFFFFF"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
 
 
def short(p):
    return LONG_TO_SHORT.get(p, p)
 
 
def read_rows(src):
    """A CSV, or a folder whose *_summary_*.csv files are concatenated. Blank rows are skipped."""
    paths = [src] if os.path.isfile(src) else sorted(glob.glob(os.path.join(src, "**", "*_summary_*.csv"), recursive=True))
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [r for r in csv.DictReader(f) if r.get("planner")]
    return rows
 
 
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h
 
 
def find_log(name, roots):
    for root in roots:
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return hits[0]
    return None
 
 
def load_log(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = ["t", "x", "y", "clearance"]
    return {c: np.array([float(r[c]) for r in rows]) for c in cols}
 
 
def draw_scene(ax, obs, t_show=None):
    for ob in obs:
        if isinstance(ob, sim2d.Circle):
            if ob.path is not None:
                ax.plot(*np.array(ob.path).T, ":", color=INK2, lw=1)
                ax.add_patch(plt.Circle(ob.c0, ob.r, fc="none", ec=INK2, ls="--", lw=1))
            else:
                ax.add_patch(plt.Circle(ob.c, ob.r, fc="#cfcfcf", ec=INK2, lw=1))
        else:
            ax.add_patch(plt.Rectangle(ob.lo, *(ob.hi - ob.lo), fc="#cfcfcf", ec=INK2, lw=1))
 
 
def outcome_matrix(rows, ref, out):
    planners = [p for p in SERIES if any(short(r["planner"]) == p for r in rows)]
    scenes = sorted({r["scene"] for r in rows})
    fig, ax = plt.subplots(figsize=(2.3 * len(scenes) + 2.2, 1.05 * len(planners) + 1.3))
    ax.set_xlim(0, len(scenes)); ax.set_ylim(0, len(planners)); ax.invert_yaxis(); ax.grid(False)
    for i, p in enumerate(planners):
        for j, s in enumerate(scenes):
            r = next((r for r in rows if short(r["planner"]) == p and r["scene"] == s), None)
            if r is None:
                continue
            o = r["outcome"]
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc=STATUS[o], alpha=0.16, ec=STATUS[o], lw=1.5))
            ax.text(j + 0.5, i + 0.33, ICON[o], ha="center", va="center", fontsize=10.5, color=INK, weight="bold")
            mc = float(r.get("min_clearance") or r.get("min_clear"))
            detail = f"min clearance {mc:+.2f} m"
            ft = r.get("first_collision_t")
            detail += f"\nfirst contact {float(ft):.1f} s" if ft not in (None, "", "None") else f"\nt = {float(r['time']):.1f} s"
            ax.text(j + 0.5, i + 0.63, detail, ha="center", va="center", fontsize=8.5, color=INK2)
            if ref:
                o2 = ref.get((p, s))
                if o2:
                    same = o2 == o
                    ax.text(j + 0.5, i + 0.86, f"2-D: {o2}" + ("" if same else "  ≠"), ha="center", va="center",
                            fontsize=8, color=INK if not same else INK2, weight="bold" if not same else "normal")
    ax.set_xticks(np.arange(len(scenes)) + 0.5, scenes)
    ax.set_yticks(np.arange(len(planners)) + 0.5, [NAMES[p] for p in planners])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    agree = sum(1 for r in rows if ref and ref.get((short(r["planner"]), r["scene"])) == r["outcome"])
    title = "Outcome per planner and scene (one run each)"
    if ref:
        title += f"; agrees with 2-D in {agree} of {len(rows)}"
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print("wrote", out)
 
 
def fixed_logs(rows, roots, out_traj, out_clear):
    planners = [p for p in SERIES if any(short(r["planner"]) == p for r in rows)]
    scenes = sorted({r["scene"] for r in rows})
    defs = {k[0]: v for k, v in sim2d.scenes().items()}
    logs = {}
    for r in rows:
        path = find_log(r["log"], roots) if r.get("log") else None
        if path:
            logs[(short(r["planner"]), r["scene"])] = load_log(path)
    if not logs:
        print("no per-run logs found; skipped trajectory and clearance figures (pass --logs <folder>)")
        return
    # trajectories
    fig, axs = plt.subplots(len(scenes), 1, figsize=(8.5, 3.1 * len(scenes)), squeeze=False)
    for ax, s in zip(axs[:, 0], scenes):
        obs, start, goal = defs[s[0]]
        draw_scene(ax, obs)
        for p in planners:
            L = logs.get((p, s))
            if L is None:
                continue
            x, y = L["x"] - L["x"][0], L["y"] - L["y"][0]       # remove the side-by-side scene offset
            ax.plot(x, y, color=SERIES[p], lw=2, label=NAMES[p])
            hit = np.flatnonzero(L["clearance"] < 0)
            if hit.size:
                ax.plot(x[hit[0]], y[hit[0]], marker="X", ms=11, color=STATUS["collision"],
                        mec="white", mew=1.5, zorder=5)
        ax.plot(0, 0, "o", color=INK, ms=6); ax.plot(*goal, marker="*", color=INK, ms=13)
        ys = np.concatenate([L["y"] - L["y"][0] for (p2, s2), L in logs.items() if s2 == s] or [np.zeros(1)])
        ax.set_aspect("equal"); ax.set_xlim(-0.5, 9); ax.set_ylim(min(-2.6, ys.min() - 0.3), max(2.6, ys.max() + 0.3))
        ax.set_title(s, loc="left", fontsize=10.5, color=INK)
        ax.set_ylabel("y (m)")
    axs[-1, 0].set_xlabel("x (m)")
    handles = [plt.Line2D([], [], color=SERIES[p], lw=2, label=NAMES[p]) for p in planners] + \
              [plt.Line2D([], [], ls="", marker="X", ms=10, color=STATUS["collision"], mec="white", label="first contact"),
               plt.Line2D([], [], ls="", marker="o", color=INK, label="start"),
               plt.Line2D([], [], ls="", marker="*", ms=12, color=INK, label="goal")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out_traj, dpi=150); plt.close(fig)
    print("wrote", out_traj)
    # clearance vs time
    fig, axs = plt.subplots(len(scenes), 1, figsize=(8.5, 2.3 * len(scenes)), sharex=True, squeeze=False)
    for ax, s in zip(axs[:, 0], scenes):
        for p in planners:
            L = logs.get((p, s))
            if L is not None:
                ax.plot(L["t"], L["clearance"], color=SERIES[p], lw=2, label=NAMES[p])
        ax.axhline(0, color=STATUS["collision"], lw=1.2)
        ax.text(0.995, 0.0, "contact", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=8.5, color=INK2)
        ax.set_title(s, loc="left", fontsize=10.5, color=INK); ax.set_ylabel("clearance (m)")
    axs[-1, 0].set_xlabel("time (s)")
    handles = [plt.Line2D([], [], color=SERIES[p], lw=2, label=NAMES[p]) for p in planners]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out_clear, dpi=150); plt.close(fig)
    print("wrote", out_clear)
 
 
def rates(rows, keys):
    out = {}
    for r in rows:
        k = tuple(short(r[x]) if x == "planner" else r[x] for x in keys)
        n, s = out.get(k, (0, 0))
        out[k] = (n + 1, s + (r["outcome"] == "success"))
    return out
 
 
def success_random(rows, ref_rows, out):
    kinds = ["static", "dynamic", "mixed"]
    planners = [p for p in SERIES if any(short(r["planner"]) == p for r in rows)]
    R = rates(rows, ["planner", "kind"]); R2 = rates(ref_rows, ["planner", "kind"]) if ref_rows else {}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.8 / len(planners)
    for i, p in enumerate(planners):
        for j, k in enumerate(kinds):
            x = j - 0.4 + w * (i + 0.5)
            if (p, k) in R:
                n, s = R[(p, k)]; ph, lo, hi = wilson(s, n)
                ax.errorbar(x, ph, yerr=[[ph - lo], [hi - ph]], fmt="o", ms=8, color=SERIES[p], capsize=0, lw=2,
                            label=NAMES[p] if j == 0 else None)
                ax.text(x, hi + 0.03, f"{s}/{n}", ha="center", fontsize=8, color=INK2)
            if (p, k) in R2:
                n2, s2 = R2[(p, k)]
                ax.plot(x + w * 0.32, s2 / n2, marker="D", ms=5, mfc="white", mec=SERIES[p], ls="",
                        label="2-D (same seeds)" if (i == 0 and j == 0) else None)
    ax.set_xticks(range(len(kinds)), kinds); ax.set_ylim(-0.02, 1.12); ax.set_ylabel("success rate")
    ax.set_title("Success rate with 95% Wilson intervals", loc="left", fontsize=11, color=INK, pad=34)
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print("wrote", out)
 
 
def success_noise(rows, ref_rows, out):
    kinds = ["static", "dynamic", "mixed"]
    KIND_COL = {"static": SERIES["APF"], "dynamic": SERIES["VFHplain"], "mixed": SERIES["VFHpred"]}
    R = rates(rows, ["sigma_disp", "kind"]); R2 = rates(ref_rows, ["sigma_disp", "kind"]) if ref_rows else {}
    sig = sorted({float(k[0]) for k in R})
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, k in enumerate(kinds):
        pts = [(s, *wilson(R[(sk, k)][1], R[(sk, k)][0])) for sk in {kk[0] for kk in R} for s in [float(sk)] if (sk, k) in R]
        pts.sort()
        if not pts:
            continue
        xs = np.array([p[0] for p in pts]); ph = np.array([p[1] for p in pts])
        off = (i - 1) * 0.012
        ax.errorbar(xs + off, ph, yerr=[ph - [p[2] for p in pts], [p[3] for p in pts] - ph], fmt="-o", ms=7, lw=2,
                    color=KIND_COL[k], capsize=0, label=k)
        if R2:
            p2 = sorted((float(sk), R2[(sk, k)][1] / R2[(sk, k)][0]) for sk in {kk[0] for kk in R2} if (sk, k) in R2)
            if p2:
                ax.plot([a for a, _ in p2], [b for _, b in p2], ls="--", lw=1.2, color=KIND_COL[k], alpha=0.8,
                        label=f"{k}, 2-D" if i == 0 else None)
    ax.set_xticks(sig); ax.set_xlabel("disparity noise σ_d (px)"); ax.set_ylabel("success rate")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("VFH+ with prediction: success vs depth noise (95% Wilson intervals)", loc="left", fontsize=11,
                 color=INK, pad=34)
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print("wrote", out)
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fixed", "random", "noise"])
    ap.add_argument("src", help="summary/merged CSV, or a run/batch folder")
    ap.add_argument("--logs", nargs="+", help="folders to search for per-run logs (default: next to src)")
    ap.add_argument("--ref2d", help="the matching experiments_2d.py CSV, to compare 2-D and 3-D")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rows = read_rows(a.src)
    ref_rows = read_rows(a.ref2d) if a.ref2d else []
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "fixed":
        ref = {(short(r["planner"]), r["scene"]): r["outcome"] for r in ref_rows}
        outcome_matrix(rows, ref, os.path.join(a.out, "outcomes_fixed.png"))
        roots = a.logs or [a.src if os.path.isdir(a.src) else os.path.dirname(os.path.abspath(a.src))]
        fixed_logs(rows, roots, os.path.join(a.out, "trajectories_fixed.png"), os.path.join(a.out, "clearance_fixed.png"))
    elif a.mode == "random":
        success_random(rows, ref_rows, os.path.join(a.out, "success_random.png"))
    else:
        success_noise(rows, ref_rows, os.path.join(a.out, "success_noise.png"))
 