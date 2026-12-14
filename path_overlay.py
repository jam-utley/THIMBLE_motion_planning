"""
path_overlay.py -- draw Thimble's path onto an overhead image of the scene.
 
The path is coloured along a Viridis gradient by time (dark purple at the start, yellow at the end);
every control tick in contact with an obstacle (clearance < 0) is drawn in bright red, and the first
contact gets a red ring. A time colour bar and a legend are added at the bottom.
 
Used by thimble_isaac_common.py at the end of every scene. It can also redraw from saved files:
    python3 path_overlay.py <..._final.png> <..._log.csv> <..._path_meta.json> [-o out.png]
Needs numpy and either OpenCV (preferred) or Pillow.
"""
import json
import numpy as np
 
try:
    import cv2
except ImportError:
    cv2 = None
 
# matplotlib's viridis at 11 evenly spaced stops (RGB), interpolated linearly
VIRIDIS = np.array([(68, 1, 84), (72, 36, 117), (65, 68, 135), (53, 95, 141), (42, 120, 142), (33, 145, 140),
                    (34, 168, 132), (68, 191, 112), (122, 209, 81), (189, 223, 38), (253, 231, 37)], float)
RED = (255, 32, 32)          # bright red for contact
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
 
 
def viridis(x):
    x = np.clip(np.asarray(x, float), 0, 1) * (len(VIRIDIS) - 1)
    i = np.minimum(np.floor(x).astype(int), len(VIRIDIS) - 2)
    f = (x - i)[..., None]
    return (VIRIDIS[i] * (1 - f) + VIRIDIS[i + 1] * f).round().astype(int)
 
 
def project_topdown(xyz, K, cam_xy, cam_h):
    """World points -> pixels for a camera looking straight down from (cam_x, cam_y, cam_h),
    with image right = world +x and image up = world +y (the orientation thimble_isaac_common sets)."""
    xyz = np.atleast_2d(np.asarray(xyz, float))
    depth = cam_h - xyz[:, 2]
    u = K[0, 2] + K[0, 0] * (xyz[:, 0] - cam_xy[0]) / depth
    v = K[1, 2] - K[1, 1] * (xyz[:, 1] - cam_xy[1]) / depth
    return np.stack([u, v], 1)
 
 
def _text(img, s, org, scale=0.7, colour=WHITE):
    if cv2 is not None:
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 4, cv2.LINE_AA)
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)
 
 
def draw_path_png(img_rgb, uv, t, clearance, out_path, title_lines=(), start_uv=None, goal_uv=None, width=5):
    """img_rgb: HxWx3 uint8 overhead frame. uv: (N,2) pixel path. t, clearance: (N,) per tick."""
    img = np.ascontiguousarray(np.asarray(img_rgb)[:, :, :3]).astype(np.uint8).copy()
    H, W = img.shape[:2]
    uv = np.asarray(uv, float); t = np.asarray(t, float); clearance = np.asarray(clearance, float)
    T = max(t[-1], 1e-6) if len(t) else 1.0
    col = viridis(t / T)
    hit = clearance < 0
    if cv2 is not None:
        P = np.round(uv).astype(int)
        for k in range(len(P) - 1):                           # viridis path, segment by segment
            cv2.line(img, tuple(P[k]), tuple(P[k + 1]), tuple(int(c) for c in col[k]), width, cv2.LINE_AA)
        for k in np.flatnonzero(hit):                         # contact on top, bright red
            if k + 1 < len(P):
                cv2.line(img, tuple(P[k]), tuple(P[k + 1]), RED, width + 3, cv2.LINE_AA)
            cv2.circle(img, tuple(P[k]), width, RED, -1, cv2.LINE_AA)
        if hit.any():
            k0 = int(np.flatnonzero(hit)[0])
            cv2.circle(img, tuple(P[k0]), 3 * width, WHITE, 5, cv2.LINE_AA)
            cv2.circle(img, tuple(P[k0]), 3 * width, RED, 3, cv2.LINE_AA)
        if start_uv is not None:
            s = tuple(np.round(start_uv).astype(int))
            cv2.circle(img, s, 9, WHITE, -1, cv2.LINE_AA); cv2.circle(img, s, 9, BLACK, 2, cv2.LINE_AA)
        if goal_uv is not None:
            g = tuple(np.round(goal_uv).astype(int))
            cv2.drawMarker(img, g, WHITE, cv2.MARKER_STAR, 30, 6, cv2.LINE_AA)
            cv2.drawMarker(img, g, BLACK, cv2.MARKER_STAR, 30, 2, cv2.LINE_AA)
        # colour bar + legend along the bottom
        x0, x1, y0 = 24, min(W - 360, 24 + 420), H - 44
        for x in range(x0, x1):
            c = viridis((x - x0) / max(x1 - x0 - 1, 1))
            cv2.line(img, (x, y0), (x, y0 + 16), tuple(int(v) for v in c), 1)
        cv2.rectangle(img, (x0, y0), (x1, y0 + 16), WHITE, 1)
        _text(img, "0 s", (x0, y0 - 8), 0.6)
        _text(img, f"{T:.1f} s", (x1 - 60, y0 - 8), 0.6)
        _text(img, "time along path", (x0 + (x1 - x0) // 2 - 80, y0 - 8), 0.6)
        lx = x1 + 40
        cv2.line(img, (lx, y0 + 8), (lx + 40, y0 + 8), RED, width + 3, cv2.LINE_AA)
        _text(img, f"contact ({int(hit.sum())} ticks)" if hit.any() else "no contact", (lx + 52, y0 + 14), 0.65,
              RED if hit.any() else WHITE)
        for k, line in enumerate(title_lines):
            _text(img, line, (16, 32 + 28 * k), 0.8)
        cv2.imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    else:
        from PIL import Image, ImageDraw
        im = Image.fromarray(img); d = ImageDraw.Draw(im)
        for k in range(len(uv) - 1):
            c = RED if hit[k] else tuple(int(v) for v in col[k])
            d.line([tuple(uv[k]), tuple(uv[k + 1])], fill=c, width=width + (3 if hit[k] else 0))
        for k, line in enumerate(title_lines):
            d.text((16, 16 + 22 * k), line, fill=WHITE)
        im.save(out_path)
    return out_path
 
 
if __name__ == "__main__":
    import argparse, csv
    ap = argparse.ArgumentParser()
    ap.add_argument("frame"); ap.add_argument("log"); ap.add_argument("meta")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    meta = json.load(open(a.meta))
    rows = list(csv.DictReader(open(a.log)))
    xyz = np.array([[float(r["x"]), float(r["y"]), meta.get("path_z", 0.02)] for r in rows])
    K = np.array(meta["K"])
    uv = project_topdown(xyz, K, meta["cam_xy"], meta["cam_h"])
    if cv2 is not None:
        frame = cv2.cvtColor(cv2.imread(a.frame), cv2.COLOR_BGR2RGB)
    else:
        from PIL import Image
        frame = np.asarray(Image.open(a.frame).convert("RGB"))
    out = a.out or a.frame.replace("_final.png", "_path.png")
    draw_path_png(frame, uv, [float(r["t"]) for r in rows], [float(r["clearance"]) for r in rows], out,
                  meta.get("title_lines", []),
                  project_topdown([[*meta["start"], 0.02]], K, meta["cam_xy"], meta["cam_h"])[0],
                  project_topdown([[*meta["goal"], 0.02]], K, meta["cam_xy"], meta["cam_h"])[0])
    print("wrote", out)
 