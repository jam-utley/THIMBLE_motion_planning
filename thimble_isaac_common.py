"""
thimble_isaac_common.py -- shared Isaac Sim runner for Thimble's local planners.
 
Runs scenes A-D (identical geometry to sim2d.py) one after another in a single Isaac Sim session,
with the same lighting, the same overhead video camera and the same outputs for every planner.
Entry scripts:
    thimble_vfh_isaac.py         VFH+ with moving-obstacle prediction
    thimble_vfh_plain_isaac.py   VFH+ without prediction
    thimble_apf_isaac.py         plain artificial potential field (baseline)
 
Run with Isaac Sim's Python, e.g.
    ./python.sh thimble_vfh_isaac.py                       # all four scenes, GUI
    ./python.sh thimble_vfh_isaac.py --headless --sigma-disp 0.25 --dropout 0.02
 
Outputs (every file name carries the wall-clock time it was started, YYYYmmdd-HHMMSS):
    runs/<planner>_<run stamp>/
        <planner>_scene<A..D>_<stamp>.mp4        overhead video, sim time + wall time burned in
        <planner>_scene<A..D>_<stamp>_log.csv    per control tick: wall time, t, pose, v, w, clearance
        <planner>_summary_<stamp>.csv            one row per scene: outcome, time, path length, ...
        <planner>_config_<stamp>.json            every parameter used
 
STATUS: written against the legacy isaacsim.core.api / isaacsim.core.prims / isaacsim.sensors.camera
APIs (Isaac Sim 4.5-5.x; still present but deprecated in 6.x). NOT run by the author. Values marked
# <-- SET must come from Thimble's USD.
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys
 
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
 
# ------------------------------------------------------------------------------------------------
# Configuration shared by every planner
# ------------------------------------------------------------------------------------------------
THIMBLE_USD = "/home/james-utley/Desktop/EC601/thimble_v2_sim/source/thimble_v2_sim/thimble_v2_sim/assets/thimble_v2.usd"         # <-- SET
THIMBLE_Z = 0.171339                              # <-- SET: root height so the feet touch the ground
ROBOT_R = 0.1345                               # <-- SET: footprint radius (m)
CAM_X, CAM_Z = 0.101, 0.250                    # <-- SET: head-camera position in the robot frame (m)
BASELINE = 0.08                              # Measure from calibration, this is rough estimate with calipers
RES = (320, 240)                             # camera resolution (low is fine for VFH)
STRIDE = 4                                   # use every 4th pixel
Z_BAND = (0.05, 0.60)                        # obstacle height band (m): above floor, below head + margin
MAX_RANGE = 4.0                              # trust depth up to this range (m)
MIN_RANGE = 0.0  
PHYSICS_HZ, CONTROL_HZ, VIDEO_FPS = 60, 10, 30
STEREO_RES = (320, 240)

VIDEO_RES = (1280, 720)
VIDEO_COVER_M = 10.5                         # metres of floor the overhead camera spans horizontally
SCENE_SPACING = 15.0                         # scenes sit side by side, this far apart in y (> MAX_RANGE)
OBST_H = 0.8                                 # obstacle height (m)
T_MAX = 90.0                                 # same time limit as sim2d.py

CLIP_RANGE = (0.01, 1000.0)  # Clips objects closer than 1 cm, no longer 1 m.
 
def stamp():
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")
 
 
def scan_error(measured, truth):
    """Median |measured - truth| over bins where both see something, and the number of bins where
    exactly one of them sees an obstacle (missed or phantom). Uses only numpy; imported lazily."""
    import numpy as np
    both = np.isfinite(measured) & np.isfinite(truth)
    one = np.isfinite(measured) ^ np.isfinite(truth)
    one &= ~np.isnan(measured)                       # unknown bins (NaN) are neither missed nor phantom
    err = float(np.median(np.abs(measured[both] - truth[both]))) if both.any() else float("nan")
    return err, int(one.sum())
 
 
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--scenes", nargs="+", default=["A", "B", "C", "D"], help="fixed scenes (ignored with --kind)")
    ap.add_argument("--kind", choices=["static", "dynamic", "mixed"], default=None,
                    help="run sim2d.random_scene(seed, kind) for each --seeds instead of the fixed scenes")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    ap.add_argument("--camera-fov", type=float, default=90.0,
                    help="stereo horizontal FOV in degrees (90 matches the 2-D bench); 0 = keep the USD default")
    ap.add_argument("--sigma-disp", type=float, default=0.0, help="disparity noise std (px); 0 = ground truth")
    ap.add_argument("--dropout", type=float, default=0.0, help="fraction of depth pixels lost")
    ap.add_argument("--d-max", type=float, default=0.0,
                    help="disparity search range (px) for a minimum range; 0 = none (pure ground truth)")
    ap.add_argument("--seed", type=int, default=0, help="noise seed for the fixed scenes (random scenes use their own seed)")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--no-video", action="store_true")
    args, unknown = ap.parse_known_args()             # Kit may pass its own flags, so don't fail on them...
    if unknown:                                       # ...but say so, so a mistyped option isn't silently ignored
        print(f"[args] ignoring unrecognised arguments: {unknown}")
    return args
 
 
def main(planner_kind: str, predict: bool, label: str):
    """planner_kind: 'vfh' or 'apf'. label: short name used in file names."""
    args = parse_args()
    from isaacsim import SimulationApp
    simulation_app = SimulationApp({"headless": args.headless})
 
    import numpy as np
    from pxr import UsdLux, UsdPhysics
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid, FixedCylinder, VisualCuboid
    from isaacsim.core.prims import SingleXFormPrim
    from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
    from isaacsim.sensors.camera import Camera
 
    import sim2d
    from vfh_plus import (VFHPlus, VFHParams, RollingGrid, MoverPredictor, DepthNoise, too_close_bins,
                          depth_to_world_points, world_to_robot, scan_from_points, wrap)
    from apf import PotentialField, APFParams
    from path_overlay import draw_path_png, project_topdown
 
    try:
        import cv2
    except ImportError:
        cv2 = None
        print("[video] OpenCV not found in Isaac Sim's Python; frames will be saved as PNG instead. "
              "Install with:  ./python.sh -m pip install opencv-python-headless")
 
    run_stamp = stamp()
    out_dir = os.path.join(args.out, f"{label}_{run_stamp}")
    os.makedirs(out_dir, exist_ok=True)
 
    # -------------------------------------------------------------------------------------------
    # Stage, lighting, scenes
    # -------------------------------------------------------------------------------------------
    world = World(stage_units_in_meters=1.0, physics_dt=1 / PHYSICS_HZ, rendering_dt=1 / PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    stage = get_current_stage()
 
    def add_explicit_lights():
        """Fallback that stands in for the viewport's Default light rig, as real stage lights."""
        dome = UsdLux.DomeLight.Define(stage, "/World/DefaultLights/Dome")
        dome.CreateIntensityAttr(1000.0)
        sun = UsdLux.DistantLight.Define(stage, "/World/DefaultLights/Key")
        sun.CreateIntensityAttr(2500.0)
        sun.CreateAngleAttr(1.0)
        from pxr import Gf, UsdGeom
        UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 30.0))
        return "explicit dome + distant light (/World/DefaultLights)"
 
    def set_default_lights():
        """Viewport Lighting menu -> Default light rig, through Kit's action registry.
 
        Action ids differ between Kit versions, so the available ones are printed and the first whose id
        mentions 'default' is used. If none exists (e.g. headless, no viewport menu), explicit lights
        are added instead, so every scene and every planner still gets the same lighting.
        """
        ext = "omni.kit.viewport.menubar.lighting"
        try:
            import omni.kit.actions.core
            reg = omni.kit.actions.core.get_action_registry()
            ids = []
            try:
                ids = [getattr(a, "id", str(a)) for a in reg.get_all_actions_for_extension(ext)]
            except Exception:
                pass
            print(f"[light] actions in {ext}: {ids}")
            for aid in [i for i in ids if "default" in i.lower()] + ["set_lighting_mode_rig_default",
                                                                     "set_lighting_mode_default"]:
                action = reg.get_action(ext, aid)
                if action is not None:
                    action.execute()
                    return f"viewport light rig via action {ext}:{aid}"
        except Exception as e:
            print(f"[light] light-rig action failed: {e}")
        return add_explicit_lights()
 
    lighting = set_default_lights()
    print(f"[light] {lighting}")
 
    # Scenes come from sim2d.py, so the geometry is identical to the 2-D bench:
    # fixed scenes A-D, or sim2d.random_scene(seed, kind) for each seed (same generator as experiments_2d.py)
    if args.kind:
        specs = [(f"{args.kind}{sd}", f"{args.kind} seed {sd}", *sim2d.random_scene(sd, args.kind), sd)
                 for sd in args.seeds]
    else:
        defs = sim2d.scenes()
        specs = [(k[0], k, *defs[k], None) for k in defs if k[0] in args.scenes]
    scenes = {}
    for i, (sid, sname, obs, start, goal, seed) in enumerate(specs):
        off = np.array([0.0, SCENE_SPACING * i])
        prims = []
        for k, ob in enumerate(obs):
            path, name = f"/World/Scene_{sid}/obs{k}", f"{sid}_obs{k}"
            if isinstance(ob, sim2d.Circle):
                moving = ob.path is not None
                prims.append(world.scene.add(FixedCylinder(
                    prim_path=path, name=name, position=np.array([*(ob.c0 + off), OBST_H / 2]),
                    radius=ob.r, height=OBST_H,
                    color=np.array([0.9, 0.5, 0.1]) if moving else np.array([0.5, 0.5, 0.5]))))
            else:
                c, size = (ob.lo + ob.hi) / 2, ob.hi - ob.lo
                prims.append(world.scene.add(FixedCuboid(
                    prim_path=path, name=name, position=np.array([*(c + off), OBST_H / 2]),
                    scale=np.array([size[0], size[1], OBST_H]), color=np.array([0.5, 0.5, 0.5]))))
        world.scene.add(VisualCuboid(prim_path=f"/World/Scene_{sid}/goal", name=f"{sid}_goal",
                                     position=np.array([*(goal + off), 0.02]),
                                     scale=np.array([0.2, 0.2, 0.04]), color=np.array([0.1, 0.8, 0.1])))
        scenes[sid] = dict(name=sname, obs=obs, prims=prims, off=off, kind=args.kind or "fixed", seed=seed,
                           start=np.array([start[0] + off[0], start[1] + off[1], start[2]]), goal=goal + off)
 
    # -------------------------------------------------------------------------------------------
    # Thimble rig, stereo pair, overhead video camera
    # -------------------------------------------------------------------------------------------
    rig = SingleXFormPrim(prim_path="/World/ThimbleRig", name="thimble_rig")
    add_reference_to_stage(usd_path=THIMBLE_USD, prim_path="/World/ThimbleRig/Thimble")
    for prim in stage.Traverse():                     # make Thimble a kinematic passenger (no falling)
        if str(prim.GetPath()).startswith("/World/ThimbleRig/Thimble"):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
 
    cams = {side: Camera(prim_path=f"/World/ThimbleRig/stereo_{side}", name=f"stereo_{side}",
                         resolution=STEREO_RES, frequency=PHYSICS_HZ) for side in ("left", "right")}
    # Capture on every render frame: at 10 Hz the frame returned can be one control tick old, i.e. taken
    # before the rig last moved, which misplaces obstacles while Thimble turns.
    video_cam = Camera(prim_path="/World/VideoCam", name="video_cam", resolution=VIDEO_RES, frequency=VIDEO_FPS)
 
    from pxr import Gf, UsdGeom
    for cam_path in ("/World/ThimbleRig/stereo_left", "/World/ThimbleRig/stereo_right", "/World/VideoCam"):
        UsdGeom.Camera(stage.GetPrimAtPath(cam_path)).GetClippingRangeAttr().Set(Gf.Vec2f(*CLIP_RANGE))
 
    if args.camera_fov > 0:                           # set the lens through USD so fx matches the 2-D bench
        from pxr import UsdGeom
        for side in cams:
            cp = UsdGeom.Camera(stage.GetPrimAtPath(f"/World/ThimbleRig/stereo_{side}"))
            ha = 20.955                                   # mm, USD default horizontal aperture
            cp.GetHorizontalApertureAttr().Set(ha)
            cp.GetVerticalApertureAttr().Set(ha * STEREO_RES[1] / STEREO_RES[0])
            cp.GetFocalLengthAttr().Set(ha / (2 * np.tan(np.radians(args.camera_fov) / 2)))
 
    world.reset()
    for side, dy in (("left", +BASELINE / 2), ("right", -BASELINE / 2)):
        cams[side].initialize()
        cams[side].set_local_pose(translation=np.array([CAM_X, dy, CAM_Z]),
                                  orientation=np.array([1.0, 0.0, 0.0, 0.0]), camera_axes="world")
        cams[side].add_rgb_to_frame()
    cams["left"].add_distance_to_image_plane_to_frame()
    video_cam.initialize()
    video_cam.add_rgb_to_frame()
 
    try:                                              # confirm the near plane really is close
        near = UsdGeom.Camera(stage.GetPrimAtPath("/World/ThimbleRig/stereo_left")).GetClippingRangeAttr().Get()[0]
        print(f"[camera] stereo clipping range near = {near:.3f} m")
        if near > 0.05:
            print("[camera] WARNING: near clipping plane > 5 cm; close obstacles will vanish from depth")
    except Exception as e:
        print(f"[camera] could not read clipping range: {e}")
    K = np.asarray(cams["left"].get_intrinsics_matrix(), dtype=float)
    FOV = 2 * np.arctan(STEREO_RES[0] / (2 * K[0, 0]))
    N_BINS = STEREO_RES[0] // (2 * STRIDE)
    Kv = np.asarray(video_cam.get_intrinsics_matrix(), dtype=float)
    video_h = (VIDEO_COVER_M / 2) * Kv[0, 0] / (VIDEO_RES[0] / 2)   # height so the view spans VIDEO_COVER_M
    # Looking straight down, image right = world +x, image up = world +y (camera_axes="world": +x forward)
    Q_DOWN = np.array([0.5, -0.5, 0.5, 0.5])
    print(f"[vfh] stereo fx={K[0, 0]:.1f}px FOV={np.degrees(FOV):.1f}deg bins={N_BINS}; video height {video_h:.1f} m")
 
    use_noise = args.sigma_disp > 0 or args.dropout > 0 or args.d_max > 0
 
    def make_noise(seed):
        """One noise generator per scene, seeded like experiments_2d.py so 2-D and 3-D runs pair up."""
        if not use_noise:
            return None
        return DepthNoise(sigma_disp=args.sigma_disp, fx=K[0, 0], baseline=BASELINE, d_max=args.d_max,
                          dropout=args.dropout, seed=seed)
 
    if use_noise:
        print(f"[noise] sigma_disp={args.sigma_disp}px dropout={args.dropout} d_max={args.d_max}px "
              f"z_min={make_noise(0).z_min:.2f} m (sigma_Z at 2 m = {4 / (K[0, 0] * BASELINE) * args.sigma_disp:.3f} m)")
 
    def set_rig_pose(pose):
        x, y, th = pose
        rig.set_world_pose(position=np.array([x, y, THIMBLE_Z]),
                           orientation=np.array([np.cos(th / 2), 0.0, 0.0, np.sin(th / 2)]))
 
    def place_movers(sc, t):
        for ob, prim in zip(sc["obs"], sc["prims"]):
            if isinstance(ob, sim2d.Circle) and ob.path is not None:
                ob.move(t)
                prim.set_world_pose(position=np.array([*(ob.c + sc["off"]), OBST_H / 2]))
 
    def grab_video_rgb():
        """Current overhead frame as HxWx3 uint8, or None."""
        try:
            rgba = video_cam.get_rgba()
        except Exception:                             # older/newer Camera APIs
            fr = video_cam.get_current_frame()
            rgba = fr.get("rgba", fr.get("rgb"))
        if rgba is None or np.size(rgba) == 0 or np.ndim(rgba) != 3:
            return None
        return np.ascontiguousarray(np.asarray(rgba)[:, :, :3]).astype(np.uint8)
 
    def project_path(xyz, cam_xy):
        """Pixels of world points in the overhead frame. Prefers Isaac Sim's own projection and reports
        how far it is from the analytic top-down projection (a large gap means a convention mismatch)."""
        manual = project_topdown(xyz, Kv, cam_xy, video_h)
        try:
            isaac = np.asarray(video_cam.get_image_coords_from_world_points(np.asarray(xyz, float)), float)
            if isaac.shape == manual.shape:
                gap = float(np.max(np.abs(isaac - manual)))
                print(f"[path] Isaac Sim projection used; differs from the analytic one by up to {gap:.1f} px")
                return isaac
        except Exception:
            pass
        print("[path] analytic top-down projection used")
        return manual
 
    class Video:
        def __init__(self, path):
            self.path, self.n, self.writer, self.png_dir = path, 0, None, None
            if args.no_video:
                return
            if cv2 is not None:
                self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, VIDEO_RES)
            else:
                self.png_dir = path.replace(".mp4", "_frames")
                os.makedirs(self.png_dir, exist_ok=True)
 
        def add(self, text_lines):
            if args.no_video:
                return
            img = grab_video_rgb()
            if img is None:
                return
            if self.writer is not None:
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                for k, line in enumerate(text_lines):
                    line, colour = line if isinstance(line, tuple) else (line, (255, 255, 255))
                    cv2.putText(bgr, line, (16, 32 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(bgr, line, (16, 32 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
                self.writer.write(bgr)
            else:
                from PIL import Image
                Image.fromarray(img).save(os.path.join(self.png_dir, f"{self.n:06d}.png"))
            self.n += 1
 
        def close(self):
            if self.writer is not None:
                self.writer.release()
            elif self.png_dir:
                print(f"[video] encode with: ffmpeg -framerate {VIDEO_FPS} -i {self.png_dir}/%06d.png "
                      f"-c:v libx264 -pix_fmt yuv420p {self.path}")
 
    # -------------------------------------------------------------------------------------------
    # Run the scenes
    # -------------------------------------------------------------------------------------------
    config = dict(planner=label, planner_kind=planner_kind, predict=predict, run_stamp=run_stamp,
                  lighting=lighting, thimble_usd=THIMBLE_USD, robot_r=ROBOT_R, baseline=BASELINE,
                  cam=[CAM_X, CAM_Z], stereo_res=STEREO_RES, fx=float(K[0, 0]), fov_deg=float(np.degrees(FOV)),
                  stride=STRIDE, z_band=Z_BAND, max_range=MAX_RANGE, physics_hz=PHYSICS_HZ,
                  control_hz=CONTROL_HZ, video_fps=VIDEO_FPS, t_max=T_MAX, sigma_disp=args.sigma_disp,
                  dropout=args.dropout, d_max=args.d_max, seed=args.seed, kind=args.kind, seeds=args.seeds,
                  camera_fov=args.camera_fov,
                  vfh=VFHParams(robot_r=ROBOT_R).__dict__, apf=APFParams(robot_r=ROBOT_R).__dict__)
    with open(os.path.join(out_dir, f"{label}_config_{stamp()}.json"), "w") as f:
        json.dump(config, f, indent=1, default=str)
 
    summary = []
    steps_per_ctrl = PHYSICS_HZ // CONTROL_HZ
    steps_per_frame = max(1, PHYSICS_HZ // VIDEO_FPS)
    dt_ctrl, dt_phys = 1.0 / CONTROL_HZ, 1.0 / PHYSICS_HZ
 
    for sid, sc in scenes.items():
        if not simulation_app.is_running():
            break
        noise = make_noise(sc["seed"] if sc["seed"] is not None else args.seed)
        scene_stamp = stamp()
        base = os.path.join(out_dir, f"{label}_scene{sid}_{scene_stamp}")
        planner = (VFHPlus(VFHParams(robot_r=ROBOT_R)) if planner_kind == "vfh"
                   else PotentialField(APFParams(robot_r=ROBOT_R)))
        grid = RollingGrid()
        pred = MoverPredictor() if predict else None
        pose, t = sc["start"].copy(), 0.0
        video_cam.set_world_pose(position=np.array([4.25 + sc["off"][0], sc["off"][1], video_h]),
                                 orientation=Q_DOWN, camera_axes="world")
        place_movers(sc, 0.0)
        set_rig_pose(pose)
        for _ in range(30):                           # warm up the renderer at the new location
            world.step(render=True)
        video = Video(base + ".mp4")
        log, collided, done, phys_step = [], False, False, 0
        first_hit, prev_local, last_clear = None, None, float("nan")
        print(f"[run] {label} scene {sc['name']} -> {base}")
 
        while simulation_app.is_running() and t < T_MAX:
            for k in range(steps_per_ctrl):
                place_movers(sc, t + k * dt_phys)
                world.step(render=True)
                if phys_step % steps_per_frame == 0:
                    video.add([f"{label} | scene {sc['name']}",
                               f"sim t = {t + k * dt_phys:6.2f} s | {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                               f"depth noise: sigma_d={args.sigma_disp}px dropout={args.dropout}",
                               (f"clearance {last_clear:+.2f} m" + ("  COLLISION" if last_clear < 0 else "")
                                + (f"  (first hit at t = {first_hit} s)" if first_hit is not None else ""),
                                (0, 0, 255) if last_clear < 0 else (255, 255, 255))])
                phys_step += 1
 
            frame = cams["left"].get_current_frame()
            depth = frame.get("distance_to_image_plane")
            if depth is None or np.size(depth) == 0:
                t += dt_ctrl
                continue
            unknown = None
            if noise is not None:
                depth = noise.apply_z(np.squeeze(np.asarray(depth)))
                unknown = too_close_bins(depth, K, N_BINS, FOV)
            cam_pos, cam_q = cams["left"].get_world_pose(camera_axes="ros")
            pts_w = depth_to_world_points(depth, K, cam_pos, cam_q, stride=STRIDE, max_depth=MAX_RANGE + 1)
            angles, ranges = scan_from_points(world_to_robot(pts_w, pose), N_BINS, FOV, Z_BAND, 0.0, MAX_RANGE)
            if unknown is not None:
                ranges[unknown] = np.nan
 
            # Perception audit: compare the scan with exact rays cast from the true geometry (sim2d.cast_rays)
            # at the current pose and at the previous control tick's pose. err_prev < err_now => stale depth.
            local = np.array([pose[0] - sc["off"][0], pose[1] - sc["off"][1], pose[2]])
            prev_local = local if prev_local is None else prev_local
            e_now, mis_now = scan_error(ranges, sim2d.cast_rays(local, angles, sc["obs"], MAX_RANGE))
            e_prev, _ = scan_error(ranges, sim2d.cast_rays(prev_local, angles, sc["obs"], MAX_RANGE))
            render_t = frame.get("rendering_time", float("nan"))
 
            grid.update(pose, angles, ranges, MAX_RANGE, dt_ctrl)
            extra = None
            if pred is not None:
                pred.update(pose, angles, ranges, t, dt_ctrl)
                extra = pred.virtual_points()
            v, w, done = planner.step(grid, pose, sc["goal"], extra)
 
            clear = sim2d.clearance(pose[:2] - sc["off"], sc["obs"], ROBOT_R)   # truth, for scoring only
            last_clear = float(clear)
            if clear < 0 and first_hit is None:
                first_hit = round(t, 2)
            collided |= clear < 0
            log.append([dt.datetime.now().isoformat(timespec="milliseconds"), round(t, 2),
                        *np.round(pose, 4), round(v, 4), round(w, 4), round(float(clear), 4),
                        round(e_now, 4), round(e_prev, 4), mis_now, render_t])
            prev_local = local
            if done:
                break
            pose = pose + dt_ctrl * np.array([v * np.cos(pose[2]), v * np.sin(pose[2]), w])
            pose[2] = float(wrap(pose[2]))
            set_rig_pose(pose)
            t += dt_ctrl
 
        video.close()
 
        # Path image: the final overhead frame with the path drawn on it (Viridis by time, red = contact)
        if log:
            for _ in range(3):                        # make sure the frame shows the final state
                world.step(render=True)
            final = grab_video_rgb()
            if final is not None:
                cam_xy = (4.25 + sc["off"][0], sc["off"][1])
                xyz = np.array([[r[2], r[3], 0.02] for r in log])
                uv = project_path(xyz, cam_xy)
                ends = project_path(np.array([[*sc["start"][:2], 0.02], [*sc["goal"], 0.02]]), cam_xy)
                ttl = [f"{label} | scene {sc['name']}",
                       f"final state at sim t = {t:.1f} s | {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"]
                draw_path_png(final, uv, [r[1] for r in log], [r[7] for r in log], base + "_path.png",
                              ttl, ends[0], ends[1])
                if cv2 is not None:                   # clean frame + projection, so the overlay can be redrawn
                    cv2.imwrite(base + "_final.png", cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
                with open(base + "_path_meta.json", "w") as f:
                    json.dump(dict(K=Kv.tolist(), cam_xy=list(cam_xy), cam_h=float(video_h), path_z=0.02,
                                   start=list(map(float, sc["start"][:2])), goal=list(map(float, sc["goal"])),
                                   title_lines=ttl), f, indent=1)
                print(f"[path] wrote {os.path.basename(base)}_path.png")
            else:
                print("[path] no overhead frame available; path image skipped")
        with open(base + "_log.csv", "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["wall_time", "t", "x", "y", "theta", "v", "omega", "clearance",
                           "scan_err_now", "scan_err_prev", "scan_mismatch", "render_time"])
            wcsv.writerows(log)
        xy = np.array([[r[2], r[3]] for r in log]) if log else np.zeros((1, 2))
        outcome = ("success" if done and not collided else "collision" if collided else "stuck/timeout")
        summary.append(dict(planner=label, kind=sc["kind"], seed=sc["seed"], scene=sc["name"], outcome=outcome, time=round(t, 1),
                            path_length=round(float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))), 2),
                            min_clearance=round(min([r[7] for r in log], default=float("nan")), 3),
                            first_collision_t=first_hit,
                            scan_err_now=round(float(np.nanmedian([r[8] for r in log])), 3) if log else None,
                            scan_err_prev=round(float(np.nanmedian([r[9] for r in log])), 3) if log else None,
                            sigma_disp=args.sigma_disp, dropout=args.dropout, d_max=args.d_max,
                            video=os.path.basename(base + ".mp4"), log=os.path.basename(base + "_log.csv"),
                            path_png=os.path.basename(base + "_path.png"),
                            started=scene_stamp))
        print(f"[run] {sc['name']}: {outcome} t={t:.1f}s")
 
    if summary:
        with open(os.path.join(out_dir, f"{label}_summary_{stamp()}.csv"), "w", newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            wcsv.writeheader()
            wcsv.writerows(summary)
    print(f"[done] outputs in {out_dir}")
    simulation_app.close()