import os
import glob
import json
import struct
import argparse
import numpy as np
import cv2

IMG_W = 3840
IMG_H = 2160

RADAR_FRAME_SIZE = 92
CAN_ID_OFFSET = 20          # theo code curation của bạn
CAN_DATA_OFFSET = 28        # 8 bytes data thường bắt đầu ở đây (đúng với radar_15.bin bạn đưa)
CAN_DATA_LEN = 8

OBJ_ID_MIN = 0x210
OBJ_ID_MAX = 0x21F

# -------------------------
# Helpers
# -------------------------
def read_uyvy_raw_bin(path: str, w=IMG_W, h=IMG_H) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    exp = w * h * 2
    if data.size != exp:
        raise ValueError(f"UYVY raw size mismatch: {path} got={data.size} expected={exp}")
    uyvy = data.reshape((h, w, 2))
    bgr = cv2.cvtColor(uyvy, cv2.COLOR_YUV2BGR_UYVY)
    return bgr

def load_cam_calib(calib_path: str):
    """
    Support either your calib.json format or cam_calib.json.
    Expected keys (one of):
      - intrinsic_matrix / distortion_coefficients
      - INTRINSIC_MATRIX / DISTORTION_COEFFICIENTS
    """
    with open(calib_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # normalize keys
    K = cfg.get("intrinsic_matrix") or cfg.get("INTRINSIC_MATRIX")
    D = cfg.get("distortion_coefficients") or cfg.get("DISTORTION_COEFFICIENTS")
    if K is None or D is None:
        raise ValueError(f"Cannot find K/D in {calib_path}")

    K = np.array(K, dtype=np.float64)
    D = np.array(D, dtype=np.float64).reshape(4, 1)  # fisheye 4 coeffs
    return K, D

def load_extrinsic_4x4(path: str):
    """
    Support formats:
      1) {"r":[[...],[...],[...]], "t":[...,...,...]}                      (root)
      2) {"extrinsic_ldr_to_cam":{"r":...,"t":...}}                        (nested)
      3) {"p_3x4":[[...],[...],[...]]}                                     (root 3x4)
      4) {"PROJECTION_MATRIX":[[...],[...],[...]]}                         (root 3x4)  <-- your ldr2cam_calib.json
      5) {"TRANSLATION":[x,y,z]}                                           (root)      <-- your radar2ldr_calib.json (assume R=I)
      6) {"T":[[4x4]]} / {"matrix":[[4x4]]} / {"extrinsic":[[4x4]]}        (root 4x4)
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    def rt_to_T(r, t):
        R = np.array(r, dtype=np.float64)
        tt = np.array(t, dtype=np.float64).reshape(3, 1)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3:4] = tt
        return T

    def p3x4_to_T(p):
        P = np.array(p, dtype=np.float64)
        if P.shape != (3, 4):
            raise ValueError(f"3x4 matrix must be shape (3,4), got {P.shape} in {path}")
        T = np.eye(4, dtype=np.float64)
        T[:3, :4] = P
        return T

    # (1) root r/t
    if "r" in cfg and "t" in cfg:
        return rt_to_T(cfg["r"], cfg["t"])

    # (2) nested extrinsic_*
    for k in ["extrinsic_ldr_to_cam", "extrinsic_radar_to_ldr", "extrinsic_rdr_to_ldr", "extrinsic_ldr_to_radar"]:
        if k in cfg and isinstance(cfg[k], dict):
            sub = cfg[k]
            if "r" in sub and "t" in sub:
                return rt_to_T(sub["r"], sub["t"])
            if "p_3x4" in sub:
                return p3x4_to_T(sub["p_3x4"])

    # (3) p_3x4 root
    if "p_3x4" in cfg:
        return p3x4_to_T(cfg["p_3x4"])

    # (4) PROJECTION_MATRIX root  (your ldr2cam_calib.json)
    if "PROJECTION_MATRIX" in cfg:
        return p3x4_to_T(cfg["PROJECTION_MATRIX"])

    # (5) TRANSLATION root (your radar2ldr_calib.json) -> assume identity rotation
    if "TRANSLATION" in cfg:
        t = np.array(cfg["TRANSLATION"], dtype=np.float64).reshape(3, )
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = t
        return T

    # (6) 4x4 matrix under common keys
    for k in ["T", "matrix", "extrinsic", "T_4x4"]:
        if k in cfg:
            T = np.array(cfg[k], dtype=np.float64)
            if T.shape == (4, 4):
                return T

    raise ValueError(f"Unknown extrinsic json format: {path}")

def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """pts Nx3 -> Nx3"""
    n = pts.shape[0]
    pts_h = np.hstack([pts, np.ones((n, 1), dtype=np.float64)])
    out = (T @ pts_h.T).T
    return out[:, :3]

def distance_to_color(dist_m: float, dmin=1.0, dmax=120.0):
    t = 0.0 if dmax <= dmin else (dist_m - dmin) / (dmax - dmin)
    t = float(np.clip(t, 0.0, 1.0))
    hue = int((1.0 - t) * 120)  # near red -> far blue-ish
    hsv = np.uint8([[[hue, 255, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])

# -------------------------
# Radar decode (YOU MAY TUNE THIS)
# -------------------------
def decode_radar_object_payload_mobis_like_js(frame92: bytes, can_id: int):
    """
    Decode giống JS viewer:
    - payloadOffset = 28
    - 1 CAN ID (0x210..0x21F) chứa 2 object (idx = (id-0x210)*2, idx+1)
    - long/lat là 12-bit packed
    - scale = 0.05
    Return list: [{"long_m":..., "lat_m":...}, ...]
    """
    payloadOffset = CAN_DATA_OFFSET  # 28

    def u8(k):
        return frame92[payloadOffset + k]

    dets = []
    base_idx = (can_id - OBJ_ID_MIN) * 2

    # ---- Obj1 (bytes 8,9,10) ----
    obj1_long_raw = u8(8) | ((u8(9) & 0x0F) << 8)
    obj1_lat_raw  = (u8(9) >> 4) | (u8(10) << 4)
    if obj1_lat_raw > 2047:
        obj1_lat_raw -= 4096

    # ---- Obj2 (bytes 24,25,26) ----
    obj2_long_raw = u8(24) | ((u8(25) & 0x0F) << 8)
    obj2_lat_raw  = (u8(25) >> 4) | (u8(26) << 4)
    if obj2_lat_raw > 2047:
        obj2_lat_raw -= 4096

    # scale theo JS: *0.05 (m)
    def push(long_raw, lat_raw, obj_idx):
        # 4095 thường là "empty" / invalid (tuỳ spec)
        if long_raw == 4095:
            return
        long_m = long_raw * 0.05
        lat_m  = lat_raw  * 0.05

        # lọc rác
        if long_m <= 0.2 or long_m > 250.0:
            return

        dets.append({"obj_idx": obj_idx, "long_m": long_m, "lat_m": lat_m})

    push(obj1_long_raw, obj1_lat_raw, base_idx)
    push(obj2_long_raw, obj2_lat_raw, base_idx + 1)

    return dets

def radar_polar_to_xyz(det):
    r = det["range_m"]
    az = np.deg2rad(det["az_deg"])
    el = np.deg2rad(det.get("el_deg", 0.0))
    # Assumption radar axis: x-forward, y-left, z-up
    x = r * np.cos(el) * np.cos(az)
    y = r * np.cos(el) * np.sin(az)
    z = r * np.sin(el)
    return np.array([x, y, z], dtype=np.float64), r

def parse_radar_bin_objects(radar_bin_path: str):
    pts = []
    dists = []

    with open(radar_bin_path, "rb") as f:
        while True:
            fr = f.read(RADAR_FRAME_SIZE)
            if not fr or len(fr) != RADAR_FRAME_SIZE:
                break

            can_id = struct.unpack("<I", fr[CAN_ID_OFFSET:CAN_ID_OFFSET+4])[0]
            if not (OBJ_ID_MIN <= can_id <= OBJ_ID_MAX):
                continue

            dets = decode_radar_object_payload_mobis_like_js(fr, can_id)

            for det in dets:
            # [FIX] Shift Radar points down to road surface (approx -1.9m from sensor)
                
                x = -det["lat_m"]
                y = -det["long_m"]
                z = -4

                pts.append([x, y, z])
                dists.append(det["long_m"])

    if not pts:
        return np.zeros((0,3), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    return np.array(pts, dtype=np.float64), np.array(dists, dtype=np.float64)

# -------------------------
# Project and draw
# -------------------------
def project_fisheye_points(K, D, pts_cam: np.ndarray):
    """
    Return: img_pts (M,2), idxs (M,) indices into original pts_cam
    """
    if pts_cam is None or len(pts_cam) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    pts_cam = np.asarray(pts_cam, dtype=np.float64)

    finite = np.isfinite(pts_cam).all(axis=1)
    idx_finite = np.where(finite)[0]
    pts_cam_f = pts_cam[finite]

    if pts_cam_f.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    front = pts_cam_f[:, 2] > 0.01
    idx_front = idx_finite[front]
    pts_front = pts_cam_f[front]

    if pts_front.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    obj = pts_front.reshape(-1, 1, 3).astype(np.float64)

    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64).reshape(4, 1)

    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)

    img_pts, _ = cv2.fisheye.projectPoints(obj, rvec, tvec, K, D)
    if img_pts is None:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.int64)

    return img_pts.reshape(-1, 2), idx_front

def draw_overlay(img_bgr, img_pts, idxs, dists, dmin, dmax, radius=5):
    out = img_bgr.copy()
    h, w = out.shape[:2]

    for k, i in enumerate(idxs):
        u, v = img_pts[k]
        ui, vi = int(round(u)), int(round(v))
        if 0 <= ui < w and 0 <= vi < h:
            color = distance_to_color(float(dists[i]), dmin, dmax)
            cv2.circle(out, (ui, vi), radius, color, -1, cv2.LINE_AA)

    return out

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser("Overlay radar (0x210..0x21F) on YUV frames from curation output")
    ap.add_argument("--seq", required=True, help="Path to curated sequence folder (contains yuv/, radar/, calib json)")
    ap.add_argument("--frame", default=None, help="Frame prefix 000015; if omitted -> process all frames found in yuv/")
    ap.add_argument("--cam_calib", default=None, help="cam calib json (default auto find in seq/)")
    ap.add_argument("--ldr2cam", default=None, help="ldr2cam_calib.json path (default auto find)")
    ap.add_argument("--radar2ldr", default=None, help="radar2ldr_calib.json path (default auto find)")
    ap.add_argument("--outdir", default=None, help="output dir (default: seq/overlay_radar)")
    ap.add_argument("--dmin", type=float, default=1.0)
    ap.add_argument("--dmax", type=float, default=120.0)
    args = ap.parse_args()

    seq = args.seq
    yuv_dir = os.path.join(seq, "yuv")
    radar_dir = os.path.join(seq, "radar")
    if not os.path.isdir(yuv_dir) or not os.path.isdir(radar_dir):
        raise FileNotFoundError("seq must contain yuv/ and radar/")

    # auto find calib files in seq root
    def auto_find(name):
        p = os.path.join(seq, name)
        return p if os.path.exists(p) else None

    cam_calib = args.cam_calib or auto_find("cam_calib.json") or auto_find("calib.json")
    ldr2cam   = args.ldr2cam   or auto_find("ldr2cam_calib.json")
    radar2ldr = args.radar2ldr or auto_find("radar2ldr_calib.json")

    if not cam_calib:
        raise FileNotFoundError("Missing cam_calib.json (or calib.json)")
    if not ldr2cam:
        raise FileNotFoundError("Missing ldr2cam_calib.json")
    if not radar2ldr:
        raise FileNotFoundError("Missing radar2ldr_calib.json")

    K, D = load_cam_calib(cam_calib)
    T_cam_from_ldr = load_extrinsic_4x4(ldr2cam)
    T_ldr_from_radar = load_extrinsic_4x4(radar2ldr)

    # Compose: radar -> lidar -> cam
    T_cam_from_radar = T_cam_from_ldr @ T_ldr_from_radar

    outdir = args.outdir or os.path.join(seq, "overlay_radar")
    os.makedirs(outdir, exist_ok=True)

    # pick frames
    if args.frame:
        yuv_bins = sorted(glob.glob(os.path.join(yuv_dir, f"{args.frame}*.bin")))
    else:
        yuv_bins = sorted(glob.glob(os.path.join(yuv_dir, "*.bin")))

    if not yuv_bins:
        print("[WARN] No yuv .bin found.")
        return

    for yuv_path in yuv_bins:
        base = os.path.splitext(os.path.basename(yuv_path))[0]
        # frame prefix is first 6 digits in your curation naming: 000015_...
        prefix = base.split("_")[0]
        radar_path = os.path.join(radar_dir, f"{prefix}.bin")
        if not os.path.exists(radar_path):
            print(f"[SKIP] {prefix}: missing radar/{prefix}.bin")
            continue

        img = read_uyvy_raw_bin(yuv_path, IMG_W, IMG_H)

        pts_radar, dists = parse_radar_bin_objects(radar_path)
        if pts_radar.shape[0] == 0:
            print(f"[WARN] {prefix}: no radar objects decoded (0x210..0x21F).")
            out_path = os.path.join(outdir, f"{prefix}_overlay.png")
            cv2.imwrite(out_path, img)
            continue

        pts_cam = transform_points(T_cam_from_radar, pts_radar)
        img_pts, idxs = project_fisheye_points(K, D, pts_cam)

        overlay = draw_overlay(img, img_pts, idxs, dists, args.dmin, args.dmax, radius=5)
        out_path = os.path.join(outdir, f"{prefix}_overlay.png")
        cv2.imwrite(out_path, overlay)

        print(f"[OK] {prefix}: saved {out_path} | radar_pts={len(dists)}")

if __name__ == "__main__":
    main()
