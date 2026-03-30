import os
import re
import json
import struct
import numpy as np
import cv2
import glob
import tkinter as tk
from tkinter import filedialog, messagebox

# =========================
# Utils: find files
# =========================
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
PCD_EXT = ".pcd"
JSON_EXT = ".json"

def pick_folder(title="Chọn folder chứa folder img, pcd và file ldr2cam_calib.json"):
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askdirectory(title=title)
    return path

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def stem(path):
    return os.path.splitext(os.path.basename(path))[0]

# =========================
# PCD reader (ASCII + binary)
# - supports fields: x y z (float)
# =========================
def read_pcd_xyz(pcd_path):
    """
    Return Nx3 float32 array of xyz
    Supports ASCII, binary, binary_compressed (compressed not supported)
    """
    with open(pcd_path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("PCD header not found")
            line_str = line.decode("utf-8", errors="ignore").strip()
            header.append(line_str)
            if line_str.lower().startswith("data"):
                data_line = line_str
                break

        # Parse header
        fields = None
        sizes = None
        types = None
        counts = None
        width = None
        height = 1
        points = None
        data_type = data_line.split()[1].lower()

        for h in header:
            hl = h.lower()
            if hl.startswith("fields"):
                fields = h.split()[1:]
            elif hl.startswith("size"):
                sizes = list(map(int, h.split()[1:]))
            elif hl.startswith("type"):
                types = h.split()[1:]
            elif hl.startswith("count"):
                counts = list(map(int, h.split()[1:]))
            elif hl.startswith("width"):
                width = int(h.split()[1])
            elif hl.startswith("height"):
                height = int(h.split()[1])
            elif hl.startswith("points"):
                points = int(h.split()[1])

        if fields is None or points is None:
            raise ValueError(f"PCD missing FIELDS/POINTS: {pcd_path}")

        # locate x,y,z indices
        def idx_of(name):
            for i, fld in enumerate(fields):
                if fld.lower() == name:
                    return i
            return None

        ix, iy, iz = idx_of("x"), idx_of("y"), idx_of("z")
        if ix is None or iy is None or iz is None:
            raise ValueError(f"PCD does not contain x,y,z fields: {fields}")

        if sizes is None:
            # assume float32
            sizes = [4] * len(fields)
        if counts is None:
            counts = [1] * len(fields)
        if types is None:
            types = ["F"] * len(fields)

        # build per-point byte stride for binary
        stride = 0
        for sz, ct in zip(sizes, counts):
            stride += sz * ct

        if data_type == "ascii":
            # remaining file is text rows
            data = f.read().decode("utf-8", errors="ignore").strip().splitlines()
            xyz = []
            for line in data:
                if not line.strip():
                    continue
                parts = line.strip().split()
                # Some PCDs have extra fields; read by indices
                try:
                    x = float(parts[ix])
                    y = float(parts[iy])
                    z = float(parts[iz])
                    xyz.append((x, y, z))
                except Exception:
                    continue
            return np.asarray(xyz, dtype=np.float32)

        if data_type == "binary_compressed":
            raise NotImplementedError("binary_compressed PCD not supported in this script.")

        if data_type == "binary":
            raw = f.read()
            expected = points * stride
            if len(raw) < expected:
                # sometimes POINTS not consistent; try best effort
                points_est = len(raw) // stride
            else:
                points_est = points

            xyz = np.empty((points_est, 3), dtype=np.float32)

            # Map field offsets
            offsets = []
            off = 0
            for sz, ct in zip(sizes, counts):
                offsets.append(off)
                off += sz * ct

            # Determine struct format for x/y/z (only support float32/float64 reasonably)
            def read_one_float(buf, base, offset, size, ftype):
                # ftype: 'F' float, 'I' int, 'U' uint
                b = buf[base + offset: base + offset + size]
                if size == 4:
                    return struct.unpack("<f", b)[0] if ftype.upper() == "F" else float(struct.unpack("<i", b)[0])
                if size == 8:
                    return struct.unpack("<d", b)[0] if ftype.upper() == "F" else float(struct.unpack("<q", b)[0])
                # fallback
                return float(struct.unpack("<f", b[:4])[0])

            for i in range(points_est):
                base = i * stride
                x = read_one_float(raw, base, offsets[ix], sizes[ix], types[ix])
                y = read_one_float(raw, base, offsets[iy], sizes[iy], types[iy])
                z = read_one_float(raw, base, offsets[iz], sizes[iz], types[iz])
                xyz[i] = (x, y, z)

            return xyz

        raise ValueError(f"Unknown PCD DATA type: {data_type}")

# =========================
# MCAM calibration parsing (CAL_TYPE_MCAM_10_2025)
# Expected JSON shape:
# {
#   "intrinsic_matrix": [[...],[...],[...]],
#   "extrinsic_ldr_to_cam": { "p_3x4": [[...],[...],[...]] },
#   "camera_model": "fisheye" or "pinhole",
#   "distortion_coefficients": [k1,k2,k3,k4],
#   "image_width": 3840, "image_height": 2160
# }
# =========================
def load_mcam_calib(calib_path):
    with open(calib_path, "r", encoding="utf-8") as f:
        calData = json.load(f)

    # 1. Intrinsic Matrix
    # Support various keys: intrinsic_matrix, INTRINSIC_MATRIX, K, cam_K
    if "intrinsic_matrix" in calData:
        K = np.array(calData["intrinsic_matrix"], dtype=np.float64)
    elif "INTRINSIC_MATRIX" in calData:
        K = np.array(calData["INTRINSIC_MATRIX"], dtype=np.float64)
    elif "K" in calData:
        K = np.array(calData["K"], dtype=np.float64)
    elif "cam_K" in calData:
        K = np.array(calData["cam_K"], dtype=np.float64)
    else:
        raise KeyError(f"Missing intrinsic matrix. Keys found: {list(calData.keys())}")

    fx = float(K[0][0]); fy = float(K[1][1])
    cx = float(K[0][2]); cy = float(K[1][2])

    # 2. Extrinsic Matrix
    P = np.eye(3, 4, dtype=np.float64)
    ext_found = False
    
    # Try standard 'extrinsic_ldr_to_cam' -> 'p_3x4'
    if "extrinsic_ldr_to_cam" in calData:
         ext = calData["extrinsic_ldr_to_cam"]
         if "p_3x4" in ext:
             P = np.array(ext["p_3x4"], dtype=np.float64)
             ext_found = True
    
    # Try direct 'p_3x4'
    if not ext_found and "p_3x4" in calData:
        P = np.array(calData["p_3x4"], dtype=np.float64)
        ext_found = True
        
    # Try 'RT' (3x4 or 4x4)
    if not ext_found and "RT" in calData:
        P = np.array(calData["RT"], dtype=np.float64)[:3, :]
        ext_found = True

    # Try 'PROJECTION_MATRIX' 
    # DEBUG analysis showed this is actually the Extrinsic Matrix (Rotation normalized [-1, 1])
    # NOT the Full Projection (K*Ext). So we use it directly.
    if not ext_found and "PROJECTION_MATRIX" in calData:
        print(" -> Found 'PROJECTION_MATRIX', using as Extrinsics (p_3x4)")
        try:
            P_full = np.array(calData["PROJECTION_MATRIX"], dtype=np.float64)
            if P_full.shape == (4, 4): 
                P = P_full[:3, :]
            elif P_full.shape == (3, 4):
                P = P_full
            else:
                print(f"Warning: Unexpected shape {P_full.shape}")
                P = P_full
            ext_found = True
        except Exception as e:
            print(f"Error reading PROJECTION_MATRIX: {e}")
            
    if not ext_found:
        print("Warning: No explicit Extrinsics found. Using Identity.")

    R = np.array([ [P[0][0], P[0][1], P[0][2]],
                   [P[1][0], P[1][1], P[1][2]],
                   [P[2][0], P[2][1], P[2][2]] ], dtype=np.float64)
    t = np.array([P[0][3], P[1][3], P[2][3]], dtype=np.float64)

    # 3. Distortion
    dist = []
    if "distortion_coefficients" in calData:
        dist = calData["distortion_coefficients"]
    elif "DISTORTION_COEFFICIENTS" in calData:
        dist = calData["DISTORTION_COEFFICIENTS"]
    elif "D" in calData:
        dist = calData["D"]
        
    k1 = float(dist[0]) if len(dist) > 0 else 0.0
    k2 = float(dist[1]) if len(dist) > 1 else 0.0
    k3 = float(dist[2]) if len(dist) > 2 else 0.0
    k4 = float(dist[3]) if len(dist) > 3 else 0.0

    # 4. Model and Size
    camera_model = "pinhole"
    if "camera_model" in calData:
        camera_model = str(calData["camera_model"]).lower()
    elif "CAMERA_MODEL" in calData:
        camera_model = str(calData["CAMERA_MODEL"]).lower()
        
    width = int(calData.get("image_width", 0) or 0)
    height = int(calData.get("image_height", 0) or 0)

    return {
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "R": R, "t": t,
        "k1": k1, "k2": k2, "k3": k3, "k4": k4,
        "camera_model": camera_model,
        "width": width, "height": height
    }

# =========================
# Projection MCAM (fisheye + pinhole)
# =========================
def project_points_mcam(xyz_lidar, cal):
    """
    xyz_lidar: Nx3
    returns:
      uv: Mx2 float
      depth: M float (Zc)
    filters Zc>0
    """
    R = cal["R"]
    t = cal["t"]

    pts = xyz_lidar.astype(np.float64)

    # LiDAR -> Camera: Xc = R * X + t  (matches your JS in CAL_TYPE_MCAM_10_2025)
    Xc = pts @ R.T + t  # Nx3

    Zc = Xc[:, 2]
    mask = Zc > 1e-6
    Xc = Xc[mask]
    Zc = Zc[mask]

    x = Xc[:, 0] / Zc
    y = Xc[:, 1] / Zc

    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]

    if cal["camera_model"] == "fisheye":
        # OpenCV fisheye-like: theta = atan(r), theta_d = theta*(1 + k1*theta^2 + ... )
        r = np.sqrt(x * x + y * y)
        # avoid division by zero
        eps = 1e-12
        theta = np.arctan(r)
        theta2 = theta * theta
        theta4 = theta2 * theta2
        theta6 = theta4 * theta2
        theta8 = theta6 * theta2

        k1, k2, k3, k4 = cal["k1"], cal["k2"], cal["k3"], cal["k4"]
        theta_d = theta * (1.0 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8)

        scale = theta_d / np.maximum(r, eps)
        x_d = x * scale
        y_d = y * scale

        u = fx * x_d + cx
        v = fy * y_d + cy
    else:
        # simple pinhole (no distortion)
        u = fx * x + cx
        v = fy * y + cy

    uv = np.stack([u, v], axis=1)
    return uv, Zc

# =========================
# Color by distance
# =========================
def colors_by_depth(depth, near_clip=None, far_clip=None, colormap=cv2.COLORMAP_JET):
    """
    depth: (N,) float
    returns BGR uint8 colors (N,3)
    """
    d = depth.copy()

    # If not provided, use robust percentiles
    if near_clip is None:
        near_clip = float(np.percentile(d, 5))
    if far_clip is None:
        far_clip = float(np.percentile(d, 95))
    if far_clip <= near_clip:
        far_clip = near_clip + 1.0

    d = np.clip(d, near_clip, far_clip)
    norm = (d - near_clip) / (far_clip - near_clip)  # 0..1

    # map to 0..255
    val = (norm * 255.0).astype(np.uint8).reshape(-1, 1)
    # applyColorMap expects 2D or 3D image; we treat as Nx1 "image"
    cm = cv2.applyColorMap(val, colormap)  # (N,1,3) BGR
    return cm.reshape(-1, 3)

# =========================
# Main overlay
# =========================
def overlay_one(image_path, pcd_path, cal, out_path,
                point_radius=1, alpha=0.85, max_points=300000, step=1, trace=False):
    print(f"Processing: {os.path.basename(image_path)}...")
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f" -> Cannot read image: {image_path}")
        return 0
    h, w = img.shape[:2]

    xyz = read_pcd_xyz(pcd_path)
    if xyz.size == 0:
        print(f" -> No points in PCD: {pcd_path}")
        return 0

    # optional sampling (avoid too heavy)
    if step > 1:
        xyz = xyz[::step]
    if xyz.shape[0] > max_points:
        idx = np.random.choice(xyz.shape[0], size=max_points, replace=False)
        xyz = xyz[idx]

    uv, depth = project_points_mcam(xyz, cal)
    
    # DEBUG: Trace first point
    if trace and xyz.shape[0] > 0:
        R = cal["R"]
        t = cal["t"]
        p0 = xyz[0].astype(np.float64)
        Xc = p0 @ R.T + t
        print(f"--- TRACE POINT 0 ---")
        print(f"Lidar: {p0}")
        print(f"Cam3D: {Xc}")
        print(f"Projected UV: {uv[0]}")
        print(f"Depth: {depth[0]}")
        print(f"---------------------")

    # keep points inside image
    u = uv[:, 0]
    v = uv[:, 1]
    m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    uv = uv[m]
    depth = depth[m]
    if uv.shape[0] == 0:
        # still save original
        print(" -> No points projected into image view.")
        cv2.imwrite(out_path, img)
        return 0

    cols = colors_by_depth(depth)

    overlay = img.copy()
    # draw points
    for (px, py), c in zip(uv.astype(np.int32), cols):
        cv2.circle(overlay, (int(px), int(py)), point_radius, (int(c[0]), int(c[1]), int(c[2])), thickness=-1)

    out = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    cv2.imwrite(out_path, out)
    print(f" -> Saved: {out_path} ({uv.shape[0]} points)")
    return uv.shape[0]

def main():
    # 1. Select Root Folder
    root_dir = pick_folder()
    if not root_dir:
        return

    print(f"Selected root: {root_dir}")
    
    # 2. Check for required subfolders and file
    img_dir = os.path.join(root_dir, "img")
    pcd_dir = os.path.join(root_dir, "pcd")
    calib_path = os.path.join(root_dir, "ldr2cam_calib.json")
    out_dir = ensure_dir(os.path.join(root_dir, "overlay"))

    if not os.path.exists(img_dir):
        print(f"Error: Missing 'img' folder in {root_dir}")
        return
    if not os.path.exists(pcd_dir):
        print(f"Error: Missing 'pcd' folder in {root_dir}")
        return
    if not os.path.exists(calib_path):
        print(f"Error: Missing 'ldr2cam_calib.json' in {root_dir}")
        return

    # 3. Load Calibration
    try:
        cal = load_mcam_calib(calib_path)
    except Exception as e:
        print(f"Error loading calib: {e}")
        return

    # 4. List Images
    img_files = []
    for ext in IMG_EXTS:
        img_files.extend(glob.glob(os.path.join(img_dir, f"*{ext}")))
    
    # Sort for deterministic order
    img_files.sort()

    if not img_files:
        print("No images found in img folder.")
        return

    print(f"Found {len(img_files)} images. Starting batch process...")

    # Parameters
    POINT_RADIUS = 2 
    ALPHA = 0.7      
    STEP = 1          
    MAX_POINTS = 500000 

    done = 0
    missed = 0
    
    first_run = True

    for img_path in img_files:
        base_name = stem(img_path)
        
        # 5. Find Matching PCD
        pcd_path = os.path.join(pcd_dir, base_name + PCD_EXT)
        
        if not os.path.exists(pcd_path):
            parts = base_name.split('_')
            if len(parts) > 1:
                short_name = parts[0]
                pcd_candidate = os.path.join(pcd_dir, short_name + PCD_EXT)
                if os.path.exists(pcd_candidate):
                    pcd_path = pcd_candidate

        if not os.path.exists(pcd_path):
            print(f"Skip: {base_name} (No matching PCD found in {pcd_dir})")
            missed += 1
            continue

        # Debug pairing
        print(f"Pair: {os.path.basename(img_path)} <-> {os.path.basename(pcd_path)}")

        out_path = os.path.join(out_dir, f"{base_name}_overlay.jpg")
        
        try:
            overlay_one(
                img_path, pcd_path, cal, out_path,
                point_radius=POINT_RADIUS,
                alpha=ALPHA,
                max_points=MAX_POINTS,
                step=STEP,
                trace=first_run
            )
            first_run = False
            done += 1
        except Exception as e:
            print(f"[FAIL] {img_path}: {e}")

    print("\n" + "="*30)
    print(f"Batch Processing Complete.")
    print(f"Processed: {done}")
    print(f"Missed/Skipped: {missed}")
    print(f"Output Directory: {out_dir}")
    
    if done > 0 and os.name == 'nt':
        os.startfile(out_dir)

if __name__ == "__main__":
    main()
