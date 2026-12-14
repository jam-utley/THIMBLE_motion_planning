"""
vfh_plus.py -- VFH+ local planner for Thimble (pure NumPy, no Isaac Sim dependency).
 
Pipeline (Ulrich & Borenstein, ICRA 1998), adapted for a forward-facing stereo camera:
    depth image -> pseudo laser scan (scan_from_points)
    scan        -> rolling, world-aligned certainty grid with HIMM-style updates + decay (RollingGrid)
    grid        -> primary polar histogram -> binary histogram (hysteresis)
                -> masked histogram (turning radius) -> candidate directions -> cost -> steering
    steering    -> unicycle command (v, omega)
 
All angles in radians, world frame, CCW positive. Robot pose = (x, y, theta).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
 
 
def wrap(a):
    """Wrap angle(s) to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
 
 
# ----------------------------------------------------------------------------------------------
# 0. Depth image -> 3-D points
# ----------------------------------------------------------------------------------------------
def quat_to_rot(q_wxyz):
    w, x, y, z = q_wxyz
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
 
 
def depth_to_world_points(depth, K, cam_pos, cam_quat_ros, stride=4, max_depth=6.0):
    """Back-project a Z-depth image (distance_to_image_plane) to world-frame points.
 
    K: 3x3 intrinsics. cam_pos / cam_quat_ros: camera pose from Camera.get_world_pose(camera_axes="ros"),
    i.e. the optical frame (+x right, +y down, +z forward). Every `stride`-th pixel is used.
    """
    d = np.asarray(depth, dtype=np.float32)
    d = d[..., 0] if d.ndim == 3 else d
    v, u = np.mgrid[0:d.shape[0]:stride, 0:d.shape[1]:stride]
    z = d[v, u]
    ok = np.isfinite(z) & (z > 0) & (z < max_depth)
    u, v, z = u[ok], v[ok], z[ok]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    p_cam = np.stack([x, y, z], 1)
    return p_cam @ quat_to_rot(cam_quat_ros).T + np.asarray(cam_pos)
 
 
def world_to_robot(pts_world, pose):
    """World points -> robot frame (+x forward, +y left, +z up). pose = (x, y, theta); ground at z = 0."""
    x, y, th = pose
    c, s = np.cos(th), np.sin(th)
    dx, dy = pts_world[:, 0] - x, pts_world[:, 1] - y
    return np.stack([c * dx + s * dy, -s * dx + c * dy, pts_world[:, 2]], 1)
 
 
# ----------------------------------------------------------------------------------------------
# 1. Depth points -> pseudo laser scan
# ----------------------------------------------------------------------------------------------
def scan_from_points(pts_robot: np.ndarray, n_bins: int, fov: float,
                     z_band=(0.05, 0.60), min_range=0.0, max_range=4.0):
    """Collapse 3-D points (robot frame: +x forward, +y left, +z up) into a 2-D range scan.
 
    Each bin keeps the nearest point inside the height band. Bins with no return get np.inf
    (= 'free up to max_range'). Bins whose nearest return is closer than min_range get np.nan
    (= 'unknown', e.g. inside a stereo camera's minimum depth) and are not used to clear cells.
    Returns (angles, ranges) with angles relative to the robot heading.
    """
    angles = np.linspace(-fov / 2, fov / 2, n_bins)
    ranges = np.full(n_bins, np.inf)
    if pts_robot.size == 0:
        return angles, ranges
    p = pts_robot[(pts_robot[:, 2] > z_band[0]) & (pts_robot[:, 2] < z_band[1])]
    r = np.hypot(p[:, 0], p[:, 1])
    a = np.arctan2(p[:, 1], p[:, 0])
    keep = (np.abs(a) <= fov / 2) & (r <= max_range)
    r, a = r[keep], a[keep]
    idx = np.clip(np.round((a + fov / 2) / fov * (n_bins - 1)).astype(int), 0, n_bins - 1)
    np.minimum.at(ranges, idx, r)
    ranges[ranges < min_range] = np.nan
    return angles, ranges
 
 
# ----------------------------------------------------------------------------------------------
# 2. Rolling certainty grid
# ----------------------------------------------------------------------------------------------
@dataclass
class RollingGrid:
    """World-aligned certainty grid that follows the robot (a local map, not a global one).
 
    HIMM-style update (Borenstein & Koren 1991): +inc on the hit cell, -dec on cells the ray
    passed through. Cells the camera cannot see are not cleared, so a time decay removes stale
    'ghosts' left by moving obstacles.
    """
    size_m: float = 8.0
    res: float = 0.1
    inc: float = 3.0
    dec: float = 1.0
    c_max: float = 15.0
    decay_per_s: float = 0.5
    c: np.ndarray = field(init=False)
    origin: np.ndarray = field(init=False)
 
    def __post_init__(self):
        self.n = int(round(self.size_m / self.res))
        self.c = np.zeros((self.n, self.n), dtype=np.float32)   # c[ix, iy]
        self.origin = None
 
    def _recentre(self, x, y):
        new = np.floor((np.array([x, y]) - self.size_m / 2) / self.res) * self.res
        if self.origin is None:
            self.origin = new
            return
        sh = np.round((new - self.origin) / self.res).astype(int)
        if np.any(sh):
            out = np.zeros_like(self.c)
            n = self.n
            sx, sy = sh
            xs = slice(max(0, sx), min(n, n + sx)); xd = slice(max(0, -sx), min(n, n - sx))
            ys = slice(max(0, sy), min(n, n + sy)); yd = slice(max(0, -sy), min(n, n - sy))
            out[xd, yd] = self.c[xs, ys]
            self.c = out
            self.origin = new
 
    def world_to_idx(self, pts):
        return np.floor((pts - self.origin) / self.res).astype(int)
 
    def cell_centres(self):
        i = (np.arange(self.n) + 0.5) * self.res
        X, Y = np.meshgrid(self.origin[0] + i, self.origin[1] + i, indexing="ij")
        return X, Y
 
    def update(self, pose, angles, ranges, max_range, dt):
        x, y, th = pose
        self._recentre(x, y)
        self.c = np.maximum(self.c - self.decay_per_s * dt, 0.0)
        known = ~np.isnan(ranges)
        a, r = angles[known], ranges[known]
        hit = np.isfinite(r) & (r <= max_range)
        r_free = np.where(hit, r, max_range) - self.res
        # free space: sample every half cell along every ray, then decrement each touched cell once
        s = np.arange(0.0, max_range, self.res * 0.5)
        S = s[None, :] * np.ones((len(a), 1))
        valid = S < r_free[:, None]
        px = x + S * np.cos(th + a)[:, None]
        py = y + S * np.sin(th + a)[:, None]
        ij = self.world_to_idx(np.stack([px[valid], py[valid]], 1))
        ok = np.all((ij >= 0) & (ij < self.n), 1)
        if ok.any():
            ij = np.unique(ij[ok], axis=0)
            self.c[ij[:, 0], ij[:, 1]] = np.maximum(self.c[ij[:, 0], ij[:, 1]] - self.dec, 0)
        # hits
        if hit.any():
            hp = np.stack([x + r[hit] * np.cos(th + a[hit]), y + r[hit] * np.sin(th + a[hit])], 1)
            ij = self.world_to_idx(hp)
            ok = np.all((ij >= 0) & (ij < self.n), 1)
            ij = np.unique(ij[ok], axis=0)
            self.c[ij[:, 0], ij[:, 1]] = np.minimum(self.c[ij[:, 0], ij[:, 1]] + self.inc, self.c_max)
 
 
# ----------------------------------------------------------------------------------------------
# 3. VFH+
# ----------------------------------------------------------------------------------------------
@dataclass
class VFHParams:
    n_sectors: int = 72            # alpha = 5 deg
    window_r: float = 2.0          # active-window radius (m)
    robot_r: float = 0.15          # Thimble footprint radius (m) -- SET FROM THE USD
    safety: float = 0.10           # extra clearance d_s (m)
    b: float = None                # m = c^2 (a - b d^2); default chosen so far cells weigh 1/5
    tau_low: float = 200.0         # binary-histogram hysteresis thresholds
    tau_high: float = 400.0
    c_mask: float = 3.0            # certainty needed for a cell to block a turning circle
    turn_r: float = 0.0            # min turning radius; 0 = can turn in place
    s_max: int = 16                # wide-valley threshold (sectors)
    mu: tuple = (5.0, 2.0, 2.0)    # cost weights: target, current heading, previous choice
    v_max: float = 0.4             # m/s
    w_max: float = 1.5             # rad/s
    k_w: float = 2.0
    h_m: float = 600.0             # density at which speed drops to 0
    goal_tol: float = 0.2
 
 
class VFHPlus:
    def __init__(self, p: VFHParams = VFHParams()):
        self.p = p
        self.alpha = 2 * np.pi / p.n_sectors
        self.sector_ang = wrap(np.arange(p.n_sectors) * self.alpha)
        self.prev_bin = np.zeros(p.n_sectors, bool)
        self.prev_choice = None
        self.debug = {}
 
    def _sector(self, ang):
        return np.round(np.mod(ang, 2 * np.pi) / self.alpha).astype(int) % self.p.n_sectors
 
    def histogram(self, grid: RollingGrid, pose, extra_pts=None, extra_c=12.0):
        p = self.p
        x, y, th = pose
        X, Y = grid.cell_centres()
        dx, dy = X - x, Y - y
        d = np.hypot(dx, dy)
        sel = (grid.c > 0) & (d <= p.window_r) & (d > 1e-6)
        c, d, dx, dy = grid.c[sel], d[sel], dx[sel], dy[sel]
        if extra_pts is not None and len(extra_pts):
            ex, ey = extra_pts[:, 0] - x, extra_pts[:, 1] - y
            ed = np.hypot(ex, ey)
            k_in = (ed <= p.window_r) & (ed > 1e-6)
            c = np.concatenate([c, np.full(k_in.sum(), extra_c)])
            d, dx, dy = np.concatenate([d, ed[k_in]]), np.concatenate([dx, ex[k_in]]), np.concatenate([dy, ey[k_in]])
        b = p.b if p.b is not None else 4.0 / p.window_r**2
        a = 1.0 + b * p.window_r**2                     # a - b*dmax^2 = 1
        m = c**2 * (a - b * d**2)
        beta = np.arctan2(dy, dx)
        rs = p.robot_r + p.safety
        gamma = np.arcsin(np.clip(rs / d, 0, 1))        # enlargement angle
        # sector k is covered by a cell if |angle(k) - beta| <= gamma  (vectorised over cells x sectors)
        cover = np.abs(wrap(self.sector_ang[None, :] - beta[:, None])) <= gamma[:, None] + self.alpha / 2
        H = m @ cover
        # binary with hysteresis
        Hb = self.prev_bin.copy()
        Hb[H > p.tau_high] = True
        Hb[H < p.tau_low] = False
        self.prev_bin = Hb
        # masked histogram (turning-radius constraint)
        rel_r, rel_l = -np.pi, np.pi
        if p.turn_r > 0:
            cr = np.array([p.turn_r * np.sin(th), -p.turn_r * np.cos(th)])
            cl = -cr
            occ = c > p.c_mask
            for xi, yi, bi in zip(dx[occ], dy[occ], beta[occ]):
                rel = wrap(bi - th)
                if rel < 0 and rel > rel_r and np.hypot(*(np.array([xi, yi]) - cr)) < p.turn_r + rs:
                    rel_r = rel
                if rel > 0 and rel < rel_l and np.hypot(*(np.array([xi, yi]) - cl)) < p.turn_r + rs:
                    rel_l = rel
        rel_k = wrap(self.sector_ang - th)
        Hm = Hb | (rel_k < rel_r) | (rel_k > rel_l)
        return H, Hb, Hm
 
    def _candidates(self, Hm, k_t):
        n, s_max = self.p.n_sectors, self.p.s_max
        free = ~Hm
        if free.all():
            return [k_t]
        if not free.any():
            return []
        start = int(np.argmax(Hm))                      # rotate so index 0 is blocked
        f = np.roll(free, -start)
        cands, i = [], 0
        while i < n:
            if f[i]:
                j = i
                while j + 1 < n and f[j + 1]:
                    j += 1
                kr, kl = (i + start) % n, (j + start) % n   # right / left valley borders
                width = j - i + 1
                if width <= s_max:
                    cands.append((kr + width // 2) % n)
                else:
                    cands += [(kr + s_max // 2) % n, (kl - s_max // 2) % n]
                    if (k_t - kr) % n <= (kl - kr) % n:         # target inside this valley
                        cands.append(k_t)
                i = j + 1
            else:
                i += 1
        return cands
 
    def step(self, grid: RollingGrid, pose, goal, extra_pts=None):
        """Return (v, omega, done)."""
        p = self.p
        x, y, th = pose
        dist = np.hypot(goal[0] - x, goal[1] - y)
        if dist < p.goal_tol:
            return 0.0, 0.0, True
        H, Hb, Hm = self.histogram(grid, pose, extra_pts)
        k_t = int(self._sector(np.arctan2(goal[1] - y, goal[0] - x)))
        k_h = int(self._sector(th))
        k_p = self.prev_choice if self.prev_choice is not None else k_h
        cands = self._candidates(Hm, k_t)
        n = p.n_sectors
        D = lambda a, b: min((a - b) % n, (b - a) % n)
        self.debug = dict(H=H, Hb=Hb, Hm=Hm, cands=cands, k_t=k_t)
        if not cands:                                   # boxed in: stop and turn to look
            self.prev_choice = None
            side = np.sign(wrap(np.arctan2(goal[1] - y, goal[0] - x) - th)) or 1.0
            return 0.0, side * p.w_max, False
        cost = [p.mu[0] * D(c, k_t) + p.mu[1] * D(c, k_h) + p.mu[2] * D(c, k_p) for c in cands]
        k_c = cands[int(np.argmin(cost))]
        self.prev_choice = k_c
        e = float(wrap(self.sector_ang[k_c] - th))
        w = float(np.clip(p.k_w * e, -p.w_max, p.w_max))
        h_c = min(H[k_c], p.h_m)
        v = p.v_max * (1 - h_c / p.h_m) * max(0.0, np.cos(e))
        if abs(e) > np.radians(60):
            v = 0.0                                     # turn in place first
        v = min(v, 0.8 * dist)                          # slow down at the goal
        self.debug["k_c"] = k_c
        return float(v), w, False
 
 
# ----------------------------------------------------------------------------------------------
# 4. Optional dynamic extension: track small moving blobs and add their predicted positions
# ----------------------------------------------------------------------------------------------
@dataclass
class Track:
    p: np.ndarray
    v: np.ndarray
    age: int = 1
    last_seen: float = 0.0
 
 
class MoverPredictor:
    """Constant-velocity prediction of small moving obstacles (not part of original VFH+).
 
    Scan hits are split into blobs; blobs narrower than max_width are matched to tracks by
    nearest neighbour; velocity is low-pass filtered. Confirmed movers are stamped as virtual
    obstacle points at p + v*tau for tau in horizons, and they keep being predicted for
    coast_s seconds after they leave the camera's field of view.
    """
    def __init__(self, gap=0.25, max_width=0.8, gate=0.5, alpha=0.5, v_min=0.08,
                 min_age=3, coast_s=2.5, horizons=(0.0, 0.5, 1.0, 1.5, 2.0), c_pred=12.0):
        self.__dict__.update(locals()); del self.__dict__["self"]
        self.tracks: list[Track] = []
 
    def _blobs(self, pose, angles, ranges):
        x, y, th = pose
        ok = np.isfinite(ranges)
        if not ok.any():
            return []
        a, r = angles[ok], ranges[ok]
        pts = np.stack([x + r * np.cos(th + a), y + r * np.sin(th + a)], 1)
        out, cur = [], [pts[0]]
        for q, prev in zip(pts[1:], pts[:-1]):
            if np.linalg.norm(q - prev) > self.gap:
                out.append(np.array(cur)); cur = []
            cur.append(q)
        out.append(np.array(cur))
        # drop blobs touching the FOV edge: their visible centroid moves as the robot turns
        edge = {0, len(out) - 1} if len(out) > 1 else set()
        res = []
        for i, b in enumerate(out):
            w = np.linalg.norm(b[-1] - b[0])
            if w <= self.max_width and not (i in edge and ok[0] and ok[-1]):
                res.append(b.mean(0))
        return res
 
    def update(self, pose, angles, ranges, t, dt):
        blobs = self._blobs(pose, angles, ranges)
        used = set()
        for tr in self.tracks:
            tr.p = tr.p + tr.v * dt                     # predict
            if not blobs:
                continue
            d = [np.linalg.norm(b - tr.p) if i not in used else np.inf for i, b in enumerate(blobs)]
            i = int(np.argmin(d))
            if d[i] < self.gate:
                used.add(i)
                v_meas = (blobs[i] - (tr.p - tr.v * dt)) / dt
                tr.v = (1 - self.alpha) * tr.v + self.alpha * v_meas
                tr.p, tr.age, tr.last_seen = blobs[i], tr.age + 1, t
        for i, b in enumerate(blobs):
            if i not in used:
                self.tracks.append(Track(b, np.zeros(2), 1, t))
        self.tracks = [tr for tr in self.tracks if t - tr.last_seen <= self.coast_s]
 
    def virtual_points(self):
        pts = []
        for tr in self.tracks:
            if tr.age >= self.min_age and np.linalg.norm(tr.v) > self.v_min:
                pts += [tr.p + tr.v * h for h in self.horizons]
        return np.array(pts).reshape(-1, 2)
 
 
# ----------------------------------------------------------------------------------------------
# 5. Stereo-like noise on ground-truth depth
# ----------------------------------------------------------------------------------------------
@dataclass
class DepthNoise:
    """Corrupt ground-truth Z-depth the way a stereo matcher would.
 
    Noise is added in DISPARITY space, d = fx * B / Z, which makes depth error grow as Z^2:
        sigma_Z ~ Z^2 / (fx * B) * sigma_disp
    Then: sub-pixel quantisation (SGBM reports 1/16 px), a minimum range where disparity exceeds the
    search limit (-> NaN, unknown), loss of returns where disparity falls below one quantum (-> inf),
    and random dropout (-> NaN) standing in for texture-less or occluded pixels.
    sigma_disp = 0 and dropout = 0 reproduce ground truth exactly (apart from min range if d_max set).
    """
    sigma_disp: float = 0.0       # px, std of disparity error (0.1 good, 0.25 typical, 0.5-1.0 poor)
    fx: float = 160.0             # px  -- use the camera's intrinsics
    baseline: float = 0.06        # m   -- Thimble's stereo baseline  # <-- SET
    d_max: float = 64.0           # px, disparity search range (numDisparities); 0 = no minimum range
    quantum: float = 1.0 / 16.0   # px
    dropout: float = 0.0          # fraction of samples lost
    seed: int = 0
 
    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
 
    @property
    def z_min(self):
        return self.fx * self.baseline / self.d_max if self.d_max > 0 else 0.0
 
    def apply_z(self, z):
        """z: array of Z-depths (inf / NaN allowed). Returns a noisy copy."""
        z = np.asarray(z, dtype=np.float64).copy()
        valid = np.isfinite(z) & (z > 0)
        fb = self.fx * self.baseline
        d = np.zeros_like(z)
        d[valid] = fb / z[valid]
        if self.sigma_disp > 0:
            d[valid] += self.rng.normal(0.0, self.sigma_disp, valid.sum())
        if self.quantum > 0:
            d[valid] = np.round(d[valid] / self.quantum) * self.quantum
        out = z.copy()
        lost = valid & (d < self.quantum)                       # too far to resolve
        too_close = valid & (self.d_max > 0) & (d > self.d_max)  # beyond search range
        ok = valid & ~lost & ~too_close
        out[ok] = fb / d[ok]
        out[lost] = np.inf
        out[too_close] = np.nan
        if self.dropout > 0:
            out[valid & (self.rng.random(z.shape) < self.dropout)] = np.nan
        return out
 
    def apply_ranges(self, angles, ranges):
        """2-D version for a range scan: convert range to Z along the optical axis and back."""
        c = np.cos(angles)
        z = np.where(np.isfinite(ranges), ranges * c, ranges)
        zn = self.apply_z(z)
        return np.where(np.isfinite(zn), zn / c, zn)
 
 
def too_close_bins(depth_noisy, K, n_bins, fov, frac=0.25):
    """Bins whose image columns are mostly 'too close to measure' (NaN from DepthNoise's min range).
 
    A real stereo camera returns nothing for an obstacle closer than z_min, so those pixels simply
    vanish from the point cloud, and an empty bin would wrongly read as free. This marks such bins
    as unknown instead. It looks only at rows at or above the image centre (roughly the camera's
    height and up) so near floor pixels don't blind every bin; it assumes a level camera.
    """
    d = np.asarray(depth_noisy, dtype=np.float64)
    d = d[..., 0] if d.ndim == 3 else d
    upper = d[: int(K[1, 2]) + 1]
    nan_frac = np.isnan(upper).mean(axis=0)                       # per image column
    u = np.arange(d.shape[1])
    az = np.arctan2(K[0, 2] - u, K[0, 0])                         # left of centre = +azimuth
    idx = np.clip(np.round((az + fov / 2) / fov * (n_bins - 1)).astype(int), 0, n_bins - 1)
    out = np.zeros(n_bins, bool)
    out[idx[nan_frac > frac]] = True
    return out
 