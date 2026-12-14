"""
thimble_vfh_isaac.py -- VFH+ navigation for Thimble in Isaac Sim, using ground-truth depth from the
left camera of a stereo pair. Thimble is moved kinematically (no step planning).
 
Run with Isaac Sim's Python:   ./python.sh thimble_vfh_isaac.py
Requires vfh_plus.py in the same folder.
 
STATUS: written against the legacy isaacsim.core.api / isaacsim.core.prims / isaacsim.sensors.camera
APIs (Isaac Sim 4.5-5.x; still present but deprecated in 6.x). NOT run by the author -- expect to fix
small API differences for your version. Every value marked  # <-- SET  must come from Thimble's USD.
"""
import os
import sys
 
from isaacsim import SimulationApp
 
simulation_app = SimulationApp({"headless": False})
 
import numpy as np                                                          # noqa: E402
from pxr import UsdPhysics                                                  # noqa: E402
from isaacsim.core.api import World                                         # noqa: E402
from isaacsim.core.api.objects import FixedCuboid, FixedCylinder, VisualCuboid  # noqa: E402
from isaacsim.core.prims import SingleXFormPrim                             # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage  # noqa: E402
from isaacsim.sensors.camera import Camera                                  # noqa: E402
 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vfh_plus import (VFHPlus, VFHParams, RollingGrid, MoverPredictor,      # noqa: E402
                      depth_to_world_points, world_to_robot, scan_from_points, wrap)
 
# ------------------------------------------------------------------------------------------------
# Configuration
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
MIN_RANGE = 0.0                              # set > 0 to mimic stereo minimum depth (e.g. 0.3)
PREDICT_MOVERS = True
START = np.array([0.0, 0.0, 0.0])            # x, y, theta
GOAL = np.array([8.0, 0.0])
PHYSICS_HZ, CONTROL_HZ = 60, 10
T_MAX = 120.0
 
# ------------------------------------------------------------------------------------------------
# Scene
# ------------------------------------------------------------------------------------------------
world = World(stage_units_in_meters=1.0, physics_dt=1 / PHYSICS_HZ, rendering_dt=1 / PHYSICS_HZ)
world.scene.add_default_ground_plane()
 
# Static obstacles: (name, centre xy, size xyz) boxes and (name, centre xy, radius) cylinders
static_boxes = [("box0", (5.75, 0.05), (0.5, 0.9, 0.8))]
static_cyls = [("cyl0", (2.0, 0.1), 0.35), ("cyl1", (3.6, -0.7), 0.40),
               ("cyl2", (4.2, 0.8), 0.30), ("cyl3", (6.8, -0.9), 0.30)]
for name, (x, y), (sx, sy, sz) in static_boxes:
    world.scene.add(FixedCuboid(prim_path=f"/World/Obstacles/{name}", name=name,
                                position=np.array([x, y, sz / 2]), scale=np.array([sx, sy, sz]),
                                color=np.array([0.5, 0.5, 0.5])))
for name, (x, y), r in static_cyls:
    world.scene.add(FixedCylinder(prim_path=f"/World/Obstacles/{name}", name=name,
                                  position=np.array([x, y, 0.4]), radius=r, height=0.8,
                                  color=np.array([0.5, 0.5, 0.5])))
 
# Moving obstacles: ping-pong between two points at constant speed
movers = [dict(name="mover0", a=(2.5, -2.0), b=(2.5, 2.0), speed=0.35, r=0.25),
          dict(name="mover1", a=(4.5, 2.0), b=(4.5, -2.0), speed=0.30, r=0.25),
          dict(name="mover2", a=(6.5, -2.0), b=(6.5, 2.0), speed=0.40, r=0.25)]
for m in movers:
    m["prim"] = world.scene.add(FixedCylinder(prim_path=f"/World/Movers/{m['name']}", name=m["name"],
                                              position=np.array([*m["a"], 0.4]), radius=m["r"],
                                              height=0.8, color=np.array([0.9, 0.5, 0.1])))
 
 
def mover_xy(m, t):
    a, b = np.array(m["a"]), np.array(m["b"])
    L = np.linalg.norm(b - a)
    s = (m["speed"] * t) % (2 * L)
    s = s if s <= L else 2 * L - s
    return a + (b - a) * s / L
 
 
world.scene.add(VisualCuboid(prim_path="/World/Goal", name="goal", position=np.array([*GOAL, 0.02]),
                             scale=np.array([0.2, 0.2, 0.04]), color=np.array([0.1, 0.8, 0.1])))
 
# Thimble rig: a plain Xform we move; Thimble's USD and the cameras ride on it
rig = SingleXFormPrim(prim_path="/World/ThimbleRig", name="thimble_rig")
add_reference_to_stage(usd_path=THIMBLE_USD, prim_path="/World/ThimbleRig/Thimble")
 
 
def make_kinematic_passenger(root_path):
    """Turn off rigid-body simulation under Thimble so the kinematic rig carries it (no falling)."""
    stage = get_current_stage()
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(root_path):
            continue
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
 
 
make_kinematic_passenger("/World/ThimbleRig/Thimble")
 
# Stereo pair, looking along the rig's +x. camera_axes="world" => identity quaternion = +x forward
cams = {}
for side, dy in (("left", +BASELINE / 2), ("right", -BASELINE / 2)):
    cams[side] = Camera(prim_path=f"/World/ThimbleRig/stereo_{side}", name=f"stereo_{side}",
                        resolution=RES, frequency=CONTROL_HZ)
 
world.reset()
for side, dy in (("left", +BASELINE / 2), ("right", -BASELINE / 2)):
    cams[side].initialize()
    cams[side].set_local_pose(translation=np.array([CAM_X, dy, CAM_Z]),
                              orientation=np.array([1.0, 0.0, 0.0, 0.0]), camera_axes="world")
cams["left"].add_distance_to_image_plane_to_frame()          # ground-truth Z-depth
cams["right"].add_rgb_to_frame()                             # kept for a later switch to SGBM
cams["left"].add_rgb_to_frame()
 
K = np.asarray(cams["left"].get_intrinsics_matrix(), dtype=float)
FOV = 2 * np.arctan(RES[0] / (2 * K[0, 0]))
N_BINS = RES[0] // (2 * STRIDE)
print(f"[vfh] fx={K[0, 0]:.1f}px  horizontal FOV={np.degrees(FOV):.1f} deg  scan bins={N_BINS}")
 
 
def set_rig_pose(pose):
    x, y, th = pose
    rig.set_world_pose(position=np.array([x, y, THIMBLE_Z]),
                       orientation=np.array([np.cos(th / 2), 0.0, 0.0, np.sin(th / 2)]))
 
 
# ------------------------------------------------------------------------------------------------
# Main loop
# ------------------------------------------------------------------------------------------------
planner = VFHPlus(VFHParams(robot_r=ROBOT_R))
grid = RollingGrid()
pred = MoverPredictor() if PREDICT_MOVERS else None
pose, t, dt = START.copy(), 0.0, 1.0 / CONTROL_HZ
steps_per_ctrl = PHYSICS_HZ // CONTROL_HZ
set_rig_pose(pose)
for _ in range(30):                                          # let the renderer warm up
    world.step(render=True)
 
log = []
while simulation_app.is_running() and t < T_MAX:
    for m in movers:
        m["prim"].set_world_pose(position=np.array([*mover_xy(m, t), 0.4]))
    for _ in range(steps_per_ctrl):
        world.step(render=True)
 
    frame = cams["left"].get_current_frame()
    depth = frame.get("distance_to_image_plane")
    if depth is None or np.size(depth) == 0:
        continue
    cam_pos, cam_q = cams["left"].get_world_pose(camera_axes="ros")
    pts_w = depth_to_world_points(depth, K, cam_pos, cam_q, stride=STRIDE, max_depth=MAX_RANGE + 1)
    pts_r = world_to_robot(pts_w, pose)
    angles, ranges = scan_from_points(pts_r, N_BINS, FOV, Z_BAND, MIN_RANGE, MAX_RANGE)
 
    grid.update(pose, angles, ranges, MAX_RANGE, dt)
    extra = None
    if pred is not None:
        pred.update(pose, angles, ranges, t, dt)
        extra = pred.virtual_points()
    v, w, done = planner.step(grid, pose, GOAL, extra)
 
    # ground-truth clearance for the metrics (the planner never sees this)
    clear = min([np.hypot(*(pose[:2] - np.array(c))) - r for _, c, r in static_cyls] +
                [np.hypot(*(pose[:2] - mover_xy(m, t))) - m["r"] for m in movers] +
                [np.hypot(*(pose[:2] - np.clip(pose[:2], np.array(c) - np.array(s[:2]) / 2,
                                                np.array(c) + np.array(s[:2]) / 2)))
                 for _, c, s in static_boxes]) - ROBOT_R
    log.append([t, *pose, v, w, clear])
    if done:
        print(f"[vfh] goal reached at t={t:.1f}s")
        break
    pose = pose + dt * np.array([v * np.cos(pose[2]), v * np.sin(pose[2]), w])
    pose[2] = float(wrap(pose[2]))
    set_rig_pose(pose)
    t += dt
 
log = np.array(log)
np.savetxt("thimble_vfh_log.csv", log, delimiter=",", header="t,x,y,theta,v,omega,clearance", comments="")
if len(log):
    print(f"[vfh] t={t:.1f}s  min clearance={log[:, 6].min():.3f} m  collided={bool((log[:, 6] < 0).any())}")
simulation_app.close()
 