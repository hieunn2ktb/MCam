import os
import glob
import numpy as np
import cv2
import struct
import shutil
import tkinter as tk
from tkinter import filedialog,messagebox

IMG_WIDTH = 3840
IMG_HEIGHT = 2160
# Kích thước frame header của YUV [cite: 112]
YUV_HEADER_SIZE = 64 
# Kích thước Bayer frame (tính toán từ trang 9) [cite: 146]
BAYER_FRAME_SIZE = 12594568 

# Thông số Lidar & Radar
LIDAR_PACKET_SIZE = 865    # [cite: 189]
RADAR_FRAME_SIZE = 92      # [cite: 230]

# LiDAR forward direction offset - raw azimuth at X-forward
# Frame 1 analysis: raw ~172° maps to sample -7.7°
# offset = 172 - (-7.7) ≈ 180°
LIDAR_FORWARD_OFFSET = 180.0

def wrap_deg(a):
    a = (a + 180.0) % 360.0 - 180.0
    return a

def axis_to_forward_deg(axis: str) -> float:
    # azimuth = atan2(y, x) (x-forward, y-left) -> 0° is +X
    if axis == "+X": return 0.0
    if axis == "-X": return 180.0
    if axis == "+Y": return 90.0
    if axis == "-Y": return -90.0
    raise ValueError("lidar_forward_axis must be one of +X/-X/+Y/-Y")

def apply_xy_transform(x: float, y: float, transform: str) -> tuple[float, float]:
    if transform == "standard":
        return x, y
    if transform == "flipx":
        return -x, y
    if transform == "flipy":
        return x, -y
    if transform == "flipxy":
        return -x, -y
    if transform == "swap":
        return y, x
    if transform == "swap_flipx":
        return -y, x
    if transform == "swap_flipy":
        return y, -x
    if transform == "swap_flipxy":
        return -y, -x
    raise ValueError(
        "lidar_xy_transform must be one of "
        "standard/flipx/flipy/flipxy/swap/swap_flipx/swap_flipy/swap_flipxy"
    )

def rotate_xy(x: float, y: float, yaw_deg: float) -> tuple[float, float]:
    if not yaw_deg:
        return x, y
    a = np.radians(float(yaw_deg))
    c = float(np.cos(a))
    s = float(np.sin(a))
    return c * x - s * y, s * x + c * y

def apply_xy_transform_and_yaw(
    x: float,
    y: float,
    transform: str,
    yaw_deg: float,
) -> tuple[float, float]:
    x, y = apply_xy_transform(x, y, transform)
    return rotate_xy(x, y, yaw_deg)

def azimuth_after_xy_transform(
    az_rel_deg: float,
    transform: str,
    yaw_deg: float,
) -> float:
    azimuth_rad = np.radians(float(az_rel_deg))
    dir_x = float(np.cos(azimuth_rad))
    dir_y = float(np.sin(azimuth_rad))
    dir_x, dir_y = apply_xy_transform_and_yaw(dir_x, dir_y, transform, yaw_deg)
    return wrap_deg(float(np.degrees(np.arctan2(dir_y, dir_x))))

def create_folder_structure(base_output_dir, seq_name):
    """Tạo cấu trúc thư mục đầu ra: img, pcd, raw, yuv, radar """
    target_dir = os.path.join(base_output_dir, seq_name)
    sub_folders = ['img', 'pcd', 'raw', 'yuv', 'radar']
    for folder in sub_folders:
        os.makedirs(os.path.join(target_dir, folder), exist_ok=True)
    return target_dir

def copy_calibration_files(src_dir, dest_dir):
    """
    Copy calib từ:
    1) src_dir (sequence dir người dùng chọn)
    2) src_dir/Front (nếu tồn tại)
    3) folder cha, ông nội... tối đa vài mức (fallback)
    """
    calib_files = ["cam_calib.json", "ldr2cam_calib.json", "radar2ldr_calib.json"]

    # các nơi ưu tiên tìm
    candidates = []
    candidates.append(src_dir)
    front = os.path.join(src_dir, "Front")
    if os.path.isdir(front):
        candidates.append(front)

    # fallback: đi lên tối đa 4 cấp
    up = src_dir
    for _ in range(4):
        up = os.path.dirname(up)
        if not up or up == os.path.dirname(up):
            break
        candidates.append(up)

    def find_file(name):
        for base in candidates:
            p = os.path.join(base, name)
            if os.path.exists(p):
                return p
        return None

    for name in calib_files:
        found = find_file(name)
        if found:
            shutil.copy(found, dest_dir)
            print(f"    [Calib] Copied {name} (from: {os.path.dirname(found)})")
        else:
            print(f"    [Calib] Warning: {name} not found (searched seq/front/parents).")

def load_timestamps(ts_file_path):
    """Đọc file .timestamp thành list float"""
    timestamps = []
    if os.path.exists(ts_file_path):
        with open(ts_file_path, 'r') as f:
            for line in f:
                try:
                    timestamps.append(float(line.strip()))
                except ValueError:
                    continue
    return np.array(timestamps)

def yuv_to_rgb_custom(y, u, v):
    """
    Chuyển đổi YUV sang RGB theo công thức đặc biệt trong tài liệu.
    """
    y = y.astype(np.float32)
    u = u.astype(np.float32)
    v = v.astype(np.float32)

    # Công thức từ trang 11 
    # B = (((4096 * y) + (7600 * (u - 128)) + (2 * (v - 128))) / 4096)
    B = (((4096 * y) + (7600 * (u - 128)) + (2 * (v - 128))) / 4096)
    
    # G = (((4096 * y) + (-767 * (u - 128)) + (-1918 * (v - 128))) / 4096)
    G = (((4096 * y) + (-767 * (u - 128)) + (-1918 * (v - 128))) / 4096)
    
    # R = (((4096 * y) + (-3 * (u - 128)) + (6449 * (v - 128))) / 4096)
    R = (((4096 * y) + (-3 * (u - 128)) + (6449 * (v - 128))) / 4096)

    # Clip giá trị về 0-255 và chuyển về uint8
    R = np.clip(R, 0, 255).astype(np.uint8)
    G = np.clip(G, 0, 255).astype(np.uint8)
    B = np.clip(B, 0, 255).astype(np.uint8)

    # Merge thành ảnh (OpenCV dùng BGR)
    img_bgr = cv2.merge([B, G, R])
    return img_bgr

def process_yuv_image(bin_path, frame_idx, output_dir_img, output_dir_yuv, filename_prefix):
    """Xử lý ảnh YUV: Tách header, convert RGB, lưu raw YUV [cite: 60, 61, 62]"""
    
    # Kích thước file YUV frame: Header (64) + W*H*2 (UYVY = 2 bytes/pixel)
    frame_data_size = IMG_WIDTH * IMG_HEIGHT * 2
    total_frame_size = YUV_HEADER_SIZE + frame_data_size

    os.makedirs(output_dir_img, exist_ok=True)
    os.makedirs(output_dir_yuv, exist_ok=True)
    
    if not os.path.exists(bin_path):
        print(f"    [Image] Error: YUV file not found: {bin_path}")
        return None

    file_size = os.path.getsize(bin_path)
    frame_offset = frame_idx * total_frame_size
    if frame_offset + YUV_HEADER_SIZE > file_size:
        print(
            f"    [Image] Error: Frame index {frame_idx} is out of file range for "
            f"{os.path.basename(bin_path)} | offset={frame_offset} file_size={file_size}"
        )
        return None

    with open(bin_path, 'rb') as f:
        # Seek đến đúng vị trí frame cần lấy
        f.seek(frame_offset)
        
        # 1. Đọc Header để lấy Frame Count [cite: 112]
        header_data = f.read(YUV_HEADER_SIZE)
        if len(header_data) != YUV_HEADER_SIZE:
            print(
                f"    [Image] Error: Cannot read full YUV header for {os.path.basename(bin_path)} "
                f"at frame {frame_idx} | expected={YUV_HEADER_SIZE} got={len(header_data)}"
            )
            return None
        # FRCMR:**** (start at 0), Frame count uint32 at offset 13 (little endian) [cite: 122]
        try:
            frame_count = struct.unpack('<I', header_data[13:17])[0]
        except struct.error as e:
            print(
                f"    [Image] Error: Cannot unpack frame count from YUV header for "
                f"{os.path.basename(bin_path)} at frame {frame_idx}: {e}"
            )
            return None
        
        # 2. Đọc Active Image Data
        raw_data = f.read(frame_data_size)
        if len(raw_data) != frame_data_size:
            print(
                f"    [Image] Error: Incomplete YUV frame data for {os.path.basename(bin_path)} "
                f"at frame {frame_idx} | expected={frame_data_size} got={len(raw_data)}"
            )
            return None
        
        # 3. Lưu Raw YUV (.bin) vào folder 'yuv' [cite: 62]
        yuv_out_path = os.path.join(output_dir_yuv, f"{filename_prefix}.bin")
        try:
            with open(yuv_out_path, 'wb') as f_out:
                f_out.write(raw_data)
        except Exception as e:
            print(f"    [Image] Error: Cannot write raw YUV file {yuv_out_path}: {e}")
            return None
            
        # 4. Convert sang RGB và lưu PNG vào folder 'img' [cite: 61]
        # Format UYVY: U0 Y0 V0 Y1
        np_data = np.frombuffer(raw_data, dtype=np.uint8)
        
        # Tách kênh (UYVY extraction)
        # U nằm ở vị trí 0, 4, 8... (chung cho 2 pixel)
        u_raw = np_data[0::4]
        # Y nằm ở vị trí 1, 3, 5... (mỗi pixel 1 giá trị Y)
        y_raw = np_data[1::2] # Lấy byte lẻ
        # V nằm ở vị trí 2, 6, 10... (chung cho 2 pixel)
        v_raw = np_data[2::4]
        
        # Phóng to U và V để khớp kích thước với Y
        try:
            u_full = np.repeat(u_raw, 2).reshape((IMG_HEIGHT, IMG_WIDTH))
            v_full = np.repeat(v_raw, 2).reshape((IMG_HEIGHT, IMG_WIDTH))
            y_full = y_raw.reshape((IMG_HEIGHT, IMG_WIDTH))
        except ValueError as e:
            print(
                f"    [Image] Error: Cannot reshape YUV frame for {os.path.basename(bin_path)} "
                f"at frame {frame_idx}: {e}"
            )
            return None
        
        img_rgb = yuv_to_rgb_custom(y_full, u_full, v_full)
        
        png_out_path = os.path.join(output_dir_img, f"{filename_prefix}.png")
        try:
            imwrite_ok = cv2.imwrite(png_out_path, img_rgb)
        except Exception as e:
            print(f"    [Image] Error: cv2.imwrite raised for {png_out_path}: {e}")
            return None

        if not imwrite_ok:
            print(
                f"    [Image] Error: cv2.imwrite returned False for {png_out_path} "
                f"(shape={img_rgb.shape}, dtype={img_rgb.dtype})"
            )
            return None

        if not os.path.exists(png_out_path):
            print(f"    [Image] Error: cv2.imwrite reported success but file not found: {png_out_path}")
            return None
        
        return frame_count
def list_sequences(input_root: str):
    """
    Nếu người dùng chọn 1 sequence -> trả về [sequence đó]
    Nếu người dùng chọn folder cha có nhiều sequence con -> trả về list các sequence con hợp lệ
    Tiêu chí hợp lệ: có Front/Video hoặc Video trực tiếp.
    """
    def is_sequence_dir(p: str) -> bool:
        base = os.path.join(p, "Front") if os.path.isdir(os.path.join(p, "Front")) else p
        return os.path.isdir(os.path.join(base, "Video"))

    if is_sequence_dir(input_root):
        return [input_root]

    # folder cha: lấy tất cả folder con cấp 1
    children = [os.path.join(input_root, d) for d in os.listdir(input_root)]
    seqs = [p for p in children if os.path.isdir(p) and is_sequence_dir(p)]
    return sorted(seqs)

def unpack_12bit_packed_to_u16(packed: bytes, width=3840, height=2160) -> np.ndarray:
    """
    12-bit packed: 3 bytes -> 2 pixels (12-bit) theo đúng PDF.
      p1 = (b0 << 4) | (b2 & 0x0F)
      p2 = (b1 << 4) | ((b2 & 0xF0) >> 4)
    Trả về ndarray uint16 shape (height, width)
    """
    raw = np.frombuffer(packed, dtype=np.uint8)
    if raw.size % 3 != 0:
        raise ValueError(f"Packed size not multiple of 3: {raw.size}")

    t = raw.reshape(-1, 3).astype(np.uint16)
    b0 = t[:, 0]
    b1 = t[:, 1]
    b2 = t[:, 2]

    p1 = (b0 << 4) | (b2 & 0x0F)
    p2 = (b1 << 4) | ((b2 & 0xF0) >> 4)

    out = np.empty(p1.size + p2.size, dtype=np.uint16)
    out[0::2] = p1
    out[1::2] = p2

    expected = width * height
    if out.size < expected:
        raise ValueError(f"Not enough pixels after unpack: {out.size} < {expected}")
    if out.size > expected:
        # nếu dư (do bạn đọc quá nhiều), cắt đúng số pixel active
        out = out[:expected]

    return out.reshape(height, width)


def process_bayer_raw(
    bin_path: str,
    target_frame_count: int,  
    fallback_idx: int, # [FIX] Fallback Index
    output_dir_raw: str,
    filename_prefix: str,
    width: int = IMG_WIDTH,
    height: int = IMG_HEIGHT,
):
    """
    Parse Bayer raw theo PDF:
      - Active image data là 12-bit packed
      - Unpack -> uint16 per pixel
      - reshape (2160, 3840)
    [FIX] Tìm frame có Frame Count khớp với YUV.
    """

    os.makedirs(output_dir_raw, exist_ok=True)

    # --- constants cho các layout hay gặp ---
    FRAME_HEADER_SIZE = 64

    # 12-bit packed size cho 1 frame active:
    packed_bytes_per_row = (width * 3) // 2               # 5760
    packed_active_size = packed_bytes_per_row * height    # 12,441,600

    # Layout 2
    LINE_HEADER_SIZE = 8
    LINE_FOOTER_SIZE = 4
    FULL_ROW_SIZE = LINE_HEADER_SIZE + packed_bytes_per_row + LINE_FOOTER_SIZE
    EMBEDDED_HEADER_ROWS = 2
    EMBEDDED_FOOTER_ROWS = 20
    TOTAL_ROWS = EMBEDDED_HEADER_ROWS + height + EMBEDDED_FOOTER_ROWS
    frame_size_layout2 = FRAME_HEADER_SIZE + TOTAL_ROWS * FULL_ROW_SIZE

    # Layout 1
    frame_size_layout1 = FRAME_HEADER_SIZE + packed_active_size

    file_size = os.path.getsize(bin_path)

    # --- Helper: Đọc Frame Count từ Header của 1 frame index ---
    def get_frame_count_at_index(f, f_idx, frame_size):
        offset = f_idx * frame_size
        if offset + 64 > file_size:
            return None
        f.seek(offset)
        hdr = f.read(64)
        # Assuming format: FRCMR:**** ... FrameCount at offset 13 (uint32)
        # Check signature generic
        if len(hdr) < 64: return None
        fc = struct.unpack('<I', hdr[13:17])[0]
        return fc

    # --- Search Logic ---
    # Ta thử giả định layout 2 trước (phổ biến hơn cho Raw High Quality)
    chosen_layout = 2
    frame_size = frame_size_layout2
    
    # 1. Check xem frame đầu tiên có đúng format không
    with open(bin_path, 'rb') as f:
        # Quick check layout 1 vs 2 logic could be complex if we don't know for sure.
        # But let's assume layout 2 primarily.
        
        # SEARCH: Simple Linear Search or Limit Search
        # Vì file rất nặng, ta không scan hết.
        # Thường raw index sẽ xấp xỉ yuv index. Ta tìm quanh yuv index.
        # Nhưng ở đây hàm không nhận index, ta phải ước lượng.
        # Tạm thời scan từ đầu hoặc scan "thông minh".
        # Để đơn giản và chính xác: Scan từ đầu, cache map nếu cần. 
        # (Nhưng function này gọi 1 lần / frame, scan lại rất lâu).
        # Tốt nhất: Scan xung quanh vị trí ước lượng (VD: target_frame_count thường tăng tuyến tính).
        pass

    # [OPTIMIZATION] Để tránh sửa quá nhiều cấu trúc, ta dùng Linear Search with "Guess".
    # Giả sử frame_idx khớp với frame count (tương đối).
    
    found_payload = None
    found_layout = None

    with open(bin_path, "rb") as f:
        # Thử tìm trong khoảng [0, 500] frames? Hay là dùng Search thông minh?
        # Cách simple nhất: Iterate tất cả frame cho đến khi thấy match.
        # Để nhanh: Tính tổng số frame.
        total_frames = file_size // frame_size_layout2
        
        # Scan loop
        # Ưu tiên tìm ở vị trí target_frame_count % total (nếu nó reset) hoặc index tương đương
        # Nhưng ta không biết index.
        # Thử scan toàn bộ (với giả định file không quá lớn - vài GB).
        # Nếu file 10GB, scan 64 byte header ok.
        
        match_idx = -1
        
        # Check Layout 2 match
        # print(f"    [DEBUG] Scanning Bayer (Layout 2, size={frame_size_layout2}). Total frames={total_frames}")
        for idx in range(total_frames):
            fc = get_frame_count_at_index(f, idx, frame_size_layout2)
            
            if fc == target_frame_count:
                match_idx = idx
                chosen_layout = 2
                break
        
        # Nếu không thấy ở layout 2, thử layout 1
        if match_idx == -1:
            total_frames_l1 = file_size // frame_size_layout1
            for idx in range(total_frames_l1):
                fc = get_frame_count_at_index(f, idx, frame_size_layout1)
                if fc == target_frame_count:
                    match_idx = idx
                    chosen_layout = 1
                    break
        
        if match_idx != -1:
            # Read payload
            if chosen_layout == 2:
                frame_size = frame_size_layout2
                f.seek(match_idx * frame_size)
                _hdr = f.read(FRAME_HEADER_SIZE)
                
                # Logic read layout 2 active rows
                active_rows = []
                for r in range(TOTAL_ROWS):
                    row = f.read(FULL_ROW_SIZE)
                    if EMBEDDED_HEADER_ROWS <= r < (EMBEDDED_HEADER_ROWS + height):
                        packed = row[LINE_HEADER_SIZE:LINE_HEADER_SIZE + packed_bytes_per_row]
                        active_rows.append(packed)
                if len(active_rows) == height:
                    found_payload = b"".join(active_rows)
                    found_layout = 2

            elif chosen_layout == 1:
                frame_size = frame_size_layout1
                f.seek(match_idx * frame_size)
                _hdr = f.read(FRAME_HEADER_SIZE)
                found_payload = f.read(packed_active_size)
                found_layout = 1

    # [FIX] Fallback to Index if Frame Count Match Fails
    if found_payload is None:
        print(f"    [Bayer] Warn: Could not find frame with FrameCount={target_frame_count}. Fallback to Index {fallback_idx}.")
        
        # Try read layout 2 at fallback_idx
        with open(bin_path, "rb") as f:
            f.seek(fallback_idx * frame_size_layout2)
            if f.tell() + frame_size_layout2 <= file_size:
                # Read header
                _hdr = f.read(FRAME_HEADER_SIZE)
                active_rows = []
                for r in range(TOTAL_ROWS):
                    row = f.read(FULL_ROW_SIZE)
                    if EMBEDDED_HEADER_ROWS <= r < (EMBEDDED_HEADER_ROWS + height):
                        packed = row[LINE_HEADER_SIZE:LINE_HEADER_SIZE + packed_bytes_per_row]
                        active_rows.append(packed)
                if len(active_rows) == height:
                    found_payload = b"".join(active_rows)
                    found_layout = 2

    if found_payload is None:
        print(f"    [Bayer] Error: Fallback also failed for index {fallback_idx}.")
        return

    # --- unpack ---
    img_u16 = unpack_12bit_packed_to_u16(found_payload, width=width, height=height)

    # lưu ra .bin uint16
    out_path = os.path.join(output_dir_raw, f"{filename_prefix}.bin")
    img_u16.tofile(out_path)

    print(
        f"    [Bayer] Saved {filename_prefix}.bin | layout={found_layout} "
        f"| FrameCnt={target_frame_count} (Found at idx {match_idx})"
    )

def save_pcd_header_customer(f, num_points):
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS intensity x y z _\n"
        "SIZE 4 4 4 4 1\n"
        "TYPE F F F F U\n"
        "COUNT 1 1 1 1 4\n"
        f"WIDTH {num_points}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {num_points}\n"
        "DATA binary\n"
    )
    f.write(header.encode("ascii"))


def find_timestamp_for_bin(bin_file):
    ts = bin_file.replace(".bin", ".timestamp")
    if os.path.exists(ts):
        return ts
    # fallback: tìm gần đúng
    cand = glob.glob(bin_file.replace(".bin", "") + "*.timestamp")
    return cand[0] if cand else None

# =========================
# FALCON-K2 LIDAR PROCESSING
# =========================

import json
import numpy as np

_FALCON_OFFSETS_CACHE = {} # Đã sửa thành Dict {bin_path: [0]} để tách Lidar1 và Lidar2

def process_lidar(
    bin_path, ts_path, target_ts, output_dir_pcd, filename_prefix,
    seq_dir_for_angles=None,
    prefer_return="strongest",
    lidar_forward_axis="+X",
    lidar_xy_transform="standard",
    lidar_xy_yaw_offset_deg=0.0,
    front_center_deg=0.0,
    front_fov_deg=360.0,  # Changed from 180 to 360 to capture all points
    front_fov_space="lidar",
    time_window_s=0.02,          
    max_packets_cap=800,       
):
    lidar_timestamps = load_timestamps(ts_path)
    if len(lidar_timestamps) == 0:
        return

    forward0 = axis_to_forward_deg(lidar_forward_axis)
    half = float(front_fov_deg) / 2.0
    if front_fov_space not in ("lidar", "output"):
        raise ValueError("front_fov_space must be 'lidar' or 'output'")

    # [CẬP NHẬT] Đã loại bỏ logic kiểm tra Lidar, mặc định luôn lấy Falcon-K2
    is_falcon_k2 = True

    BLOCK_CHANNELS = 128
    BLOCK_SIZE = 384  # 128 * 3
    BODY_SIZE = 776 
    HEADER_SIZE = 6
    PRE_HEADER_SIZE = 6
    FILE_PREFIX_SIZE = 4  # Az1(2)+Blk1(384)+Az2(2)+Blk2(384)+CRC1(4)
    BODY_OFFSET = FILE_PREFIX_SIZE + PRE_HEADER_SIZE + HEADER_SIZE   # skip 4 bytes header (the 865B spec you have)

    valid_points = []
    last_rm = None
    debug_printed = 0
    t0 = float(target_ts) - float(time_window_s)
    t1 = float(target_ts) + float(time_window_s)

    lidar_timestamps = load_timestamps(ts_path)
    if lidar_timestamps.size > 0:
        idxs = np.where((lidar_timestamps >= t0) & (lidar_timestamps <= t1))[0]
        if idxs.size == 0:
            idx = int((np.abs(lidar_timestamps - target_ts)).argmin())
            idxs = np.array([idx], dtype=np.int64)
    else:
        idxs = np.array([], dtype=np.int64)

    # ==========================
    # FALCON-K2 Lidar Variable Payload
    # ==========================
    # Bước 1: Quét toàn bộ Index offset để biết vị trí từng gói tin 
    # (Để trích mẫu cho từng khung hình Camera nhằm tránh sinh file vài GB)
    global _FALCON_OFFSETS_CACHE
    if bin_path not in _FALCON_OFFSETS_CACHE:
        _FALCON_OFFSETS_CACHE[bin_path] = [0]
    
    offsets_cache = _FALCON_OFFSETS_CACHE[bin_path]
    
    with open(bin_path, 'rb') as f_in:
        # Pre-calculate offsets up to the maximum index needed
        max_idx_needed = idxs[-1] if idxs.size > 0 else 0
        while len(offsets_cache) <= max_idx_needed:
            current_offset = offsets_cache[-1]
            f_in.seek(current_offset)
            hdr = f_in.read(4)
            if len(hdr) < 4:
                break
            p_len = struct.unpack('<I', hdr)[0]
            
            f_in.seek(p_len, os.SEEK_CUR)
            offsets_cache.append(f_in.tell())
        
        out_inno_path = os.path.join(output_dir_pcd, f"{filename_prefix}.inno_pc")
        with open(out_inno_path, "wb") as f_out:
            for i in idxs:
                i = int(i)
                if i >= len(offsets_cache) - 1:
                    continue
                
                f_in.seek(offsets_cache[i])
                hdr = f_in.read(4)
                if len(hdr) == 4:
                    payload_len = struct.unpack('<I', hdr)[0]
                    payload = f_in.read(payload_len)
                    
                    # BẮT BUỘC: Không ghi `hdr` (4 bytes wrapper), chỉ ghi raw payload
                    # vì định dạng chuẩn của inno_pc chỉ chứa payload. 
                    f_out.write(payload)
    
    print(f"    [Falcon-K2 Lidar] Merged into {filename_prefix}.inno_pc")
    
    # TỰ ĐỘNG GỌI SDK ĐỂ EXTRACT PCD
    import subprocess
    pcd_out_path = os.path.join(output_dir_pcd, f"{filename_prefix}.pcd")
    
    # [CẬP NHẬT] Đổi sang dùng `get_pcd` của Seyond inno-lidar-sdk
    # Nếu chạy lỗi [WinError 2], hãy thay get_pcd_cmd bằng đường dẫn tuyệt đối tới get_pcd.exe đã build!
    get_pcd_cmd = "get_pcd" 
    
    try:
        subprocess.run([
            get_pcd_cmd, 
            "--inno-pc-filename", out_inno_path,
            "--frame-start", "0",
            "--frame-number", "100", # Extract tất cả frame trong .inno_pc (chỉ có 1 frame vật lý)
            "--output-filename", pcd_out_path
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"    [Falcon-K2 Lidar] Successfully generated PCD.")
        os.remove(out_inno_path)
    except Exception as e:
        print(f"    [Lỗi Seyond SDK] Không thể gọi {get_pcd_cmd}: {e}")
        print("    --> Vui lòng build 'inno-lidar-sdk/apps/tools/get_pcd' thành file get_pcd.exe và cài đặt vào PATH, hoặc ghi đè trực tiếp đường dẫn nó vào code.")

import json

def load_calibration_json(calib_path):
    with open(calib_path, 'r', encoding='utf-8') as f:
        calib = json.load(f)
    
    # Nếu dùng chuẩn mới curation.json
    if "CAMERA" in calib and "LIDAR" in calib:
        cam_int = calib["CAMERA"]["CAL_INTRINSICS"]
        ldr_ext = calib["LIDAR"]["CAL_LDR1_EXTRINSICS"]
        
        K = np.array(cam_int["INTRINSIC_MATRIX"], dtype=np.float64)
        D = np.array(cam_int["DISTORTION_COEFFICIENTS"], dtype=np.float64)
        
        extrinsic = np.array(ldr_ext["PROJECTION_MATRIX"], dtype=np.float64)
        R = extrinsic[:, :3]
        t = extrinsic[:, 3:4]
        
        rdr_ext = calib.get("RADAR", {}).get("EXTRINSICS", {})
        rdr2ldr_t = np.array(rdr_ext.get("RDR2LDR_TRANSLATION", [0,0,0]), dtype=np.float64)
        return R, t, K, D, rdr2ldr_t
    
    # Fallback cho định dạng cũ
    extrinsic = np.array(calib["PROJECTION_MATRIX"], dtype=np.float64)
    R = extrinsic[:, :3]
    t = extrinsic[:, 3:4]
    K = np.array(calib["INTRINSIC_MATRIX"], dtype=np.float64)
    D = np.array(calib["DISTORTION_COEFFICIENTS"], dtype=np.float64)
    return R, t, K, D, np.zeros(3)

def read_pcd_points(pcd_path):
    points = []
    with open(pcd_path, "rb") as f:
        for line in f:
            if line.startswith(b"DATA binary"):
                break
        
        while True:
            data = f.read(20)
            if not data or len(data) < 20:
                break
            intensity, x, y, z, _ = struct.unpack("<ffffI", data)
            points.append([x, y, z])
    return np.array(points)

def project_pcd_to_image(pcd_path, img_path, calib_path, output_path):
    if not os.path.exists(pcd_path) or not os.path.exists(img_path) or not os.path.exists(calib_path):
        return
    
    R, t, K, D, _ = load_calibration_json(calib_path)
    points_3d = read_pcd_points(pcd_path)
    if len(points_3d) == 0:
        return
        
    img = cv2.imread(img_path)
    if img is None:
        return
        
    h, w = img.shape[:2]
    rvec, _ = cv2.Rodrigues(R)
    
    points_3d = points_3d.reshape(-1, 1, 3).astype(np.float64)
    points_2d, _ = cv2.fisheye.projectPoints(points_3d, rvec, t, K, D)
    points_2d = points_2d.reshape(-1, 2)
    
    points_cam = (R @ points_3d.reshape(-1, 3).T + t).T
    valid_idx = np.where(points_cam[:, 2] > 0)[0]
    
    for i in valid_idx:
        u, v = int(points_2d[i, 0]), int(points_2d[i, 1])
        if 0 <= u < w and 0 <= v < h:
            depth = points_cam[i, 2]
            c = min(255, max(0, int(depth * 5)))
            cv2.circle(img, (u, v), 2, (0, 255-c, c), -1)
            
    cv2.imwrite(output_path, img)

def project_radar_to_image(radar_bin_path, img_path, calib_path, output_path):
    if not os.path.exists(radar_bin_path) or not os.path.exists(img_path) or not os.path.exists(calib_path):
        return
        
    R, t, K, D, rdr_to_ldr_t = load_calibration_json(calib_path)
    img = cv2.imread(img_path)
    if img is None:
        return
    
    # Parse CAN messages (92 bytes, 2 obj)
    objects_veh = []
    with open(radar_bin_path, 'rb') as f:
        while True:
            msg = f.read(92)
            if len(msg) < 92:
                break
            msg_id = struct.unpack('<I', msg[20:24])[0]
            if not (0x210 <= msg_id <= 0x21F):
                continue
                
            payload = msg[28:28+64]
            p_int = int.from_bytes(payload, 'little')
            
            def get_unsigned(val, shift, bits):
                return (val >> shift) & ((1 << bits) - 1)
            
            def get_signed(val, shift, bits):
                u = get_unsigned(val, shift, bits)
                if u >= (1 << (bits - 1)):
                    u -= (1 << bits)
                return u
                
            obj1_long = get_unsigned(p_int, 64, 12)
            obj1_lat = get_signed(p_int, 76, 12)
            obj2_long = get_unsigned(p_int, 192, 12)
            obj2_lat = get_signed(p_int, 204, 12)
            
            # Giả định: X (longitudinal), Y (lateral). 0xFFF = invalid/no object
            if obj1_long != 0xFFF:
                long_m = obj1_long * 0.05
                lat_m = obj1_lat * 0.05
                objects_veh.append([long_m, lat_m, 0.0])
                
            if obj2_long != 0xFFF:
                long_m = obj2_long * 0.05
                lat_m = obj2_lat * 0.05
                objects_veh.append([long_m, lat_m, 0.0])
                
    if len(objects_veh) == 0:
        cv2.imwrite(output_path, img) 
        return
        
    # Translate Radar Veh -> Lidar Sys -> Camera
    # Chú ý: Trục T có thể cần đổi dấu tuỳ coordinate alignment
    points_3d = np.array(objects_veh, dtype=np.float64)
    # Lidar = Radar + Trans (trong vehicle sys)
    points_3d_ldr = points_3d + rdr_to_ldr_t
    
    # Tuy nhiên, theo PPTX: y_rdr 축상 횡방향 거리 값이 lidar와 반대
    # Cần đảo chiều trục Y radar nếu áp vào LiDAR coordinate 
    points_3d_ldr[:, 1] = -points_3d_ldr[:, 1]
    
    h, w = img.shape[:2]
    rvec, _ = cv2.Rodrigues(R)
    
    points_3d_ldr = points_3d_ldr.reshape(-1, 1, 3).astype(np.float64)
    points_2d, _ = cv2.fisheye.projectPoints(points_3d_ldr, rvec, t, K, D)
    points_2d = points_2d.reshape(-1, 2)
    
    points_cam = (R @ points_3d_ldr.reshape(-1, 3).T + t).T
    valid_idx = np.where(points_cam[:, 2] > 0)[0]
    
    for i in valid_idx:
        u, v = int(points_2d[i, 0]), int(points_2d[i, 1])
        if 0 <= u < w and 0 <= v < h:
            # Circle overlay size = 10 (theo V.1.10 PPTX)
            cv2.circle(img, (u, v), 10, (0, 0, 255), 2)
            cv2.putText(img, "R", (u-5, v-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
    cv2.imwrite(output_path, img)

def process_radar(bin_path, ts_path, target_ts, output_dir_radar, filename_prefix):
    """
    Trích xuất Radar Data:
    Lấy dữ liệu trong khoảng Target TS ± 55ms[cite: 66, 268].
    Chỉ lưu CAN ID 0x210 ~ 0x21F.
    """
    radar_timestamps = load_timestamps(ts_path)
    if len(radar_timestamps) == 0: return
    
    # Tìm khoảng index theo Spec v2.0
    start_time = target_ts - 0.030
    end_time = target_ts + 0.030
    
    indices = np.where((radar_timestamps >= start_time) & (radar_timestamps <= end_time))[0]
    
    if len(indices) == 0: return
    
    start_idx = indices[0]
    end_idx = indices[-1]
    
    output_bin_path = os.path.join(output_dir_radar, f"{filename_prefix}.bin")
    
    with open(bin_path, 'rb') as f_in, open(output_bin_path, 'wb') as f_out:
        f_in.seek(start_idx * RADAR_FRAME_SIZE)
        
        # Đọc từng frame trong khoảng thời gian để lọc ID
        for _ in indices:
            frame_data = f_in.read(RADAR_FRAME_SIZE)
            if len(frame_data) < RADAR_FRAME_SIZE: break
            
            # Parse Msg ID tại offset 20 (4 bytes) [cite: 277]
            msg_id = struct.unpack('<I', frame_data[20:24])[0]
            
            # [FIX] Filter ID 0x210 - 0x21F as requested
            if 0x210 <= msg_id <= 0x21F:
                f_out.write(frame_data)


def main(start_idx, step_count, input_dir, output_dir, params, max_frames=None):
    """
    Hàm chính điều khiển luồng curation.
    Đã sửa để nhận đường dẫn từ giao diện chọn thư mục.
    """
    seq_name = os.path.basename(input_dir)
    target_dir = create_folder_structure(output_dir, seq_name)
    
    print("------------------------------------------------")
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print("------------------------------------------------")

    # Tìm file nguồn theo filter (ví dụ: "20260318_152519") để không dính file split
    import re
    m = re.search(r'(\d{8}_\d{6})', input_dir)
    t_f = m.group(1) if m else "*"

    base_dir = os.path.join(input_dir, "Front") if os.path.isdir(os.path.join(input_dir, "Front")) else input_dir

    video_dir = os.path.join(base_dir, "Video")
    lidar_dir = os.path.join(base_dir, "LiDAR")
    radar_dir = os.path.join(base_dir, "FRONT_RADAR")

    yuv_files = sorted(glob.glob(os.path.join(video_dir, f"FRCMR_IMG_*_UYVY_{t_f}*.bin")))
    yuv_ts_files = sorted(glob.glob(os.path.join(video_dir, f"FRCMR_IMG_*_UYVY_{t_f}*.timestamp")))
    bayer_files = sorted(glob.glob(os.path.join(video_dir, f"FRCMR_IMG_FR_RCCG12_{t_f}*.bin")))
    lidar_files = sorted(glob.glob(os.path.join(lidar_dir, f"FRCMR_Lidar1_{t_f}*.bin")))
    lidar_ts_files = sorted(glob.glob(os.path.join(lidar_dir, f"FRCMR_Lidar1_{t_f}*.timestamp")))
    
    # THÊM MỚI: Quét Lidar 2
    lidar2_files = sorted(glob.glob(os.path.join(lidar_dir, f"FRCMR_Lidar2_{t_f}*.bin")))
    lidar2_ts_files = sorted(glob.glob(os.path.join(lidar_dir, f"FRCMR_Lidar2_{t_f}*.timestamp")))
    
    radar_files = sorted(glob.glob(os.path.join(radar_dir, f"FRCMR_FRONT_RADAR_{t_f}*.bin")))
    radar_ts_files = sorted(glob.glob(os.path.join(radar_dir, f"FRCMR_FRONT_RADAR_{t_f}*.timestamp")))

    if not yuv_files:
        print("Lỗi: Không tìm thấy file YUV (UYVY)!")
        return
    
    # Copy file calibration [cite: 43, 73]
    print("Copying calibration files...")
    copy_calibration_files(input_dir, target_dir)

    # Pre-load Lidar timestamps for Nearest Neighbor search
    lidar_cache_ts = None
    if lidar_ts_files:
        lidar_cache_ts = load_timestamps(lidar_ts_files[0])
        print(f"Loaded {len(lidar_cache_ts)} Lidar timestamps for sync.")

    count = 0
    current_idx = start_idx

    print(f"Bắt đầu xử lý Sequence: {seq_name}")

    # Vòng lặp chính
    while True:

        if max_frames is not None and count >= max_frames:
            break
        any_has_frame = False
        for yuv_bin in yuv_files:
            ts_file = find_timestamp_for_bin(yuv_bin)
            if not ts_file:
                continue
            ts_arr = load_timestamps(ts_file)
            if current_idx < len(ts_arr):
                any_has_frame = True
                break

        if not any_has_frame:
            break
        # [MODIFIED] Use timestamp for filename
        # Determine filename from timestamp
        ref_timestamp = None
        
        # 1. Priority: Find timestamp from "IMG_FR_" (Front Camera)
        for yuv_bin in yuv_files:
            if "IMG_FR_" in os.path.basename(yuv_bin):
                ts_file = find_timestamp_for_bin(yuv_bin)
                if ts_file:
                    ts_arr = load_timestamps(ts_file)
                    if current_idx < len(ts_arr):
                        ref_timestamp = ts_arr[current_idx]
                        break
        
        # 2. Fallback: Any available camera if Front not found
        if ref_timestamp is None:
             for yuv_bin in yuv_files:
                ts_file = find_timestamp_for_bin(yuv_bin)
                if ts_file:
                    ts_arr = load_timestamps(ts_file)
                    if current_idx < len(ts_arr):
                        ref_timestamp = ts_arr[current_idx]
                        break

        # Sửa theo chuẩn v2.0: Luôn dùng 6 chữ số index
        filename_prefix = f"{current_idx:06d}"
        print(f"Processing frame: {filename_prefix}...")

        shared_output_prefix = filename_prefix
        if ref_timestamp is not None:
            shared_output_prefix = "{:.6f}".format(ref_timestamp)
            if lidar_cache_ts is not None and len(lidar_cache_ts) > 0:
                idx_l_preview = int(np.abs(lidar_cache_ts - ref_timestamp).argmin())
                shared_output_prefix = "{:.6f}".format(lidar_cache_ts[idx_l_preview])

        # 1. Xử lý YUV & Image
        target_ts = None
        frame_count_val = None
        for yuv_bin in yuv_files:
            ts_file = find_timestamp_for_bin(yuv_bin)
            if not ts_file:
                print(f"[Warn] Không tìm thấy timestamp cho {os.path.basename(yuv_bin)} -> skip")
                continue

            yuv_timestamps = load_timestamps(ts_file)
            if current_idx >= len(yuv_timestamps):
                print(
                    f"    [Image] Skip: Frame index {current_idx} vuot so timestamp "
                    f"cua {os.path.basename(ts_file)} | total_timestamps={len(yuv_timestamps)}"
                )
                continue
            
            # Trích xuất phần tên cam đúng cách (vd FRCMR_IMG_FR_UYVY_2026..) để lưu
            # Tuy nhiên name prefix output theo PPTX chỉ nên lấy time hoặc đơn giản.
            # Để fix lỗi Projection, ta hardcode cam_tag "IMG_FR" nếu chứa nó.
            if "IMG_FR" in os.path.basename(yuv_bin):
                cam_tag = "IMG_FR"
            else:
                cam_tag = "IMG_UNKNOWN"
            
            # Sửa định dạng ảnh xuất ra là IMG_FR thay vì nguyên cái file name
            filename_prefix_cam = f"{shared_output_prefix}_{cam_tag}_"

            try:
                ffc = process_yuv_image(
                    yuv_bin, 
                    current_idx, 
                    os.path.join(target_dir, 'img'), 
                    os.path.join(target_dir, 'yuv'), 
                    filename_prefix_cam
                    )
            except Exception as e:
                print(
                    f"    [Image] Error: Unexpected failure while exporting PNG from "
                    f"{os.path.basename(yuv_bin)} at frame {current_idx}: {e}"
                )
                ffc = None

            if ffc is None:
                print(
                    f"    [Image] Skip: Khong xuat duoc anh PNG cho "
                    f"{os.path.basename(yuv_bin)} frame {current_idx}"
                )
                continue
            if cam_tag == "IMG_FR":
                frame_count_val = ffc
            if target_ts is None or cam_tag == "IMG_FR":
                target_ts = yuv_timestamps[current_idx]

        if target_ts is None:
            print(f"[Warn] Không tìm thấy timestamp hợp lệ cho frame {filename_prefix} -> skip Lidar/Radar/Bayer")
            current_idx += step_count
            count += 1
            continue
        

        # 2. Xử lý Lidar (Sync theo Nearest Neighbor)
        pcd_filename = shared_output_prefix
        if lidar_files and lidar_ts_files:
            # Tìm timestamp Lidar gần nhất với ảnh hiện tại
            l_ts_to_cut = target_ts
            pcd_filename = shared_output_prefix

            if lidar_cache_ts is not None and len(lidar_cache_ts) > 0:
                idx_l = int(np.abs(lidar_cache_ts - target_ts).argmin())
                l_ts_to_cut = lidar_cache_ts[idx_l]
                pcd_filename = "{:.6f}".format(l_ts_to_cut)
                
                diff_s = abs(l_ts_to_cut - target_ts)
                print(f"    [Sync] Cam={target_ts:.6f} -> Lidar={l_ts_to_cut:.6f} (Diff={diff_s:.4f}s)")

            process_lidar(
                lidar_files[0], 
                lidar_ts_files[0], 
                l_ts_to_cut, 
                os.path.join(target_dir, 'pcd'), 
                f"UpperLidar_{pcd_filename}",
                seq_dir_for_angles=input_dir,
                prefer_return=str(params.get("lidar_return", "strongest")),
                lidar_forward_axis=params["lidar_axis"],
                lidar_xy_transform=params.get("lidar_xy_transform", "standard"),
                lidar_xy_yaw_offset_deg=params.get("lidar_xy_yaw_offset_deg", 0.0),
                front_center_deg=params["lidar_center"],
                front_fov_deg=params["lidar_fov"],
                front_fov_space=str(params.get("lidar_fov_space", "lidar")),
                time_window_s=float(params.get("lidar_time_window_s", 0.05)),
                max_packets_cap=int(params.get("lidar_max_packets_cap", 8000)),
            )
            
        if lidar2_files and lidar2_ts_files and target_ts is not None:
            l2_ts_to_cut = target_ts
            if lidar_cache_ts is not None and len(lidar_cache_ts) > 0:
                idx_l = int(np.abs(lidar_cache_ts - target_ts).argmin())
                l2_ts_to_cut = lidar_cache_ts[idx_l]
            
            process_lidar(
                lidar2_files[0], 
                lidar2_ts_files[0], 
                l2_ts_to_cut, 
                os.path.join(target_dir, 'pcd'), 
                f"LowerLidar_{pcd_filename}",
                seq_dir_for_angles=input_dir,
                prefer_return=str(params.get("lidar_return", "strongest")),
                lidar_forward_axis=params["lidar_axis"],
                lidar_xy_transform=params.get("lidar_xy_transform", "standard"),
                lidar_xy_yaw_offset_deg=params.get("lidar_xy_yaw_offset_deg", 0.0),
                front_center_deg=params["lidar_center"],
                front_fov_deg=params["lidar_fov"],
                front_fov_space=str(params.get("lidar_fov_space", "lidar")),
                time_window_s=float(params.get("lidar_time_window_s", 0.05)),
                max_packets_cap=int(params.get("lidar_max_packets_cap", 8000)),
            )

        # 3. Xử lý Radar (Sync Time ±55ms)
        if radar_files and radar_ts_files:
            process_radar(
                radar_files[0], 
                radar_ts_files[0], 
                target_ts, 
                os.path.join(target_dir, 'radar'), 
                filename_prefix
            )

        # 4. Xử lý Bayer (Sync theo Frame Count)
        # 4. Xử lý Bayer (Sync theo Frame Count)
        if bayer_files:
            if frame_count_val is not None:
                process_bayer_raw(
                    bin_path=bayer_files[0],
                    target_frame_count=frame_count_val,  # [FIX] Matching by Frame Count
                    fallback_idx=current_idx,            # [FIX] Pass current index as fallback
                    output_dir_raw=os.path.join(target_dir, "raw"),
                    filename_prefix=filename_prefix
                )
            else:
                print(f"    [Bayer] Skip: Cannot determine Frame Count from YUV.")
        
        # [ADD] Project PCD và Radar to Image
        # Tìm curation.json, ưu tiên curation.json hơn files lẻ
        calib_path = None
        curation_path = os.path.join(input_dir, "curation.json")
        if os.path.exists(curation_path):
            calib_path = curation_path
        else:
            cands = glob.glob(os.path.join(input_dir, "ldr_cam_cal_*.json"))
            if cands: calib_path = cands[0]
            
        if calib_path and target_ts is not None:
            proj_out_dir = os.path.join(target_dir, 'proj_img')
            os.makedirs(proj_out_dir, exist_ok=True)
            for cam_tag in ["IMG_FR"]:
                png_path = os.path.join(target_dir, 'img', f"{shared_output_prefix}_{cam_tag}_.png")
                
                # Chiếu PCD
                pcd_path = os.path.join(target_dir, 'pcd', f"UpperLidar_{pcd_filename}.pcd")
                out_path_pcd = os.path.join(proj_out_dir, f"{shared_output_prefix}_proj_pcd.png")
                project_pcd_to_image(pcd_path, png_path, calib_path, out_path_pcd)
                
                # Chiếu Radar
                radar_bin = os.path.join(target_dir, 'radar', f"{filename_prefix}.bin")
                out_path_radar = os.path.join(proj_out_dir, f"{shared_output_prefix}_proj_radar.png")
                # Truyền png nguyên gốc để overlay radar riêng, hoặc truyền out_path_pcd nếu muốn gộp chung overlay
                project_radar_to_image(radar_bin, png_path, calib_path, out_path_radar)

        current_idx += step_count
        count += 1

    print("Hoàn thành quá trình Curation và Projection!")

def ask_terminal_params():
    def ask_str(prompt, default=None):
        s = input(f"{prompt}" + (f" [{default}]" if default is not None else "") + ": ").strip()
        if s == "" and default is not None:
            return str(default)
        return s

    def ask_int(prompt, default=None, allow_blank=False):
        while True:
            s = ask_str(prompt, default if not allow_blank else "")
            if allow_blank and s.strip() == "":
                return None
            try:
                return int(s)
            except ValueError:
                print("  ❌ Vui lòng nhập số nguyên.")

    def ask_float(prompt, default=None):
        while True:
            s = ask_str(prompt, default)
            try:
                return float(s)
            except ValueError:
                print("  ❌ Vui lòng nhập số (float).")

    # --- folder ---
    input_dir = ask_str("Nhập folder INPUT (sequence hoặc root chứa nhiều sequence)")
    input_dir = input_dir.strip('"').strip("'")

    output_dir = ask_str("Nhập folder OUTPUT")
    output_dir = output_dir.strip('"').strip("'")

    # --- basic params ---
    start_idx = ask_int("start_idx", 0)
    step_count = ask_int("step_count", 1)
    if step_count <= 0:
        print("  ⚠️ step_count <= 0 không hợp lệ, set về 1")
        step_count = 1

    max_frames = ask_int("max_frames (để trống = all)", allow_blank=True)

    # --- Basic Lidar Falcon-K2 Params ---
    lidar_type = "Falcon-K2"

    while True:
        lidar_axis = ask_str("lidar_axis (+X/-X/+Y/-Y)", "+X").upper()
        if lidar_axis in ["+X", "-X", "+Y", "-Y"]:
            break
        print("  ❌ lidar_axis phải là +X/-X/+Y/-Y")

    lidar_center = ask_float("lidar_center_deg", 0.0)
    lidar_fov = ask_float("lidar_fov_deg", 180.0)
    if lidar_fov <= 0:
        print("  ⚠️ lidar_fov <= 0 không hợp lệ, set về 180")
        print("  ⚠️ lidar_fov <= 0 không hợp lệ, set về 180")
        lidar_fov = 180.0

    # --- lidar return (Hardcoded to both) ---
    lidar_return = "both"
    params = {
        "ok": True,
        "start_idx": start_idx,
        "step_count": step_count,
        "max_frames": max_frames,
        "lidar_type": lidar_type,
        "lidar_axis": lidar_axis,
        "lidar_center": lidar_center,
        "lidar_fov": lidar_fov,
        "lidar_return": lidar_return,
    }
    return input_dir, output_dir, params
   
def ask_params():
    win = tk.Tk()
    win.title("Curation Parameters")

    def add_row(r, label, default):
        tk.Label(win, text=label).grid(row=r, column=0, sticky="w", padx=8, pady=4)
        e = tk.Entry(win, width=28)
        e.insert(0, str(default))
        e.grid(row=r, column=1, padx=8, pady=4)
        return e

    # --- basic params ---
    e_start  = add_row(0, "start_idx", 0)
    e_step   = add_row(1, "step_count", 1)
    e_max    = add_row(2, "max_frames (blank = all)", "")

    # --- lidar params ---
    e_axis   = add_row(3, "lidar_forward_axis (+X/-X/+Y/-Y)", "+X")
    e_center = add_row(4, "lidar_front_center_deg", 0.0)
    e_fov    = add_row(5, "lidar_front_fov_deg", 180.0)
    e_return = None # Hardcoded to both

    result = {"ok": False}

    def on_ok():
        try:
            start_idx = int(e_start.get().strip())
            step_count = int(e_step.get().strip())
            if step_count <= 0:
                raise ValueError("step_count must be > 0")

            max_raw = e_max.get().strip()
            max_frames = None if max_raw == "" else int(max_raw)

            axis = e_axis.get().strip().upper()
            center = float(e_center.get().strip())
            fov = float(e_fov.get().strip())
            if axis not in ["+X", "-X", "+Y", "-Y"]:
                raise ValueError("lidar_forward_axis must be one of +X/-X/+Y/-Y")
            if fov <= 0:
                raise ValueError("lidar_front_fov_deg must be > 0")

            result.update({
                "ok": True,
                "start_idx": start_idx,
                "step_count": step_count,
                "max_frames": max_frames,
                "lidar_axis": axis,
                "lidar_center": center,
                "lidar_fov": fov,
                "lidar_return": "both",
            })
            win.destroy()
        except Exception as ex:
            messagebox.showerror("Invalid input", str(ex))

    tk.Button(win, text="OK", command=on_ok).grid(row=7, column=0, columnspan=2, pady=10)
    win.mainloop()
    return result

# --- COPY ĐÈ VÀO PHẦN CUỐI CÙNG CỦA FILE (thay thế đoạn if __name__ cũ) ---

if __name__ == "__main__":
    print("=== MCAM CURATION TOOL (Terminal Input) ===")

    input_selected, output_selected, params = ask_terminal_params()

    print("\n--- THÔNG TIN ĐÃ NHẬP ---")
    print(f"Input      : {input_selected}")
    print(f"Output     : {output_selected}")
    print(f"start_idx  : {params['start_idx']}")
    print(f"step_count : {params['step_count']}")
    print(f"max_frames : {params['max_frames']}")
    print(f"lidar_axis : {params['lidar_axis']}")
    print(f"lidar_center: {params['lidar_center']}")
    print(f"lidar_fov  : {params['lidar_fov']}")
    print(f"lidar_return: {params['lidar_return']}")
    print("--------------------------\n")

    print("-> Đang quét tìm các sequence...", flush=True)
    seq_list = list_sequences(input_selected)

    if not seq_list:
        print("❌ KHÔNG TÌM THẤY SEQUENCE DỮ LIỆU HỢP LỆ (Cần có folder Video bên trong).")
        raise SystemExit(1)

    print(f"-> Tìm thấy {len(seq_list)} sequence. Bắt đầu xử lý...", flush=True)

    for i, seq_path in enumerate(seq_list):
        print(f"\n==================================================")
        print(f"RUNNING {i+1}/{len(seq_list)}: {os.path.basename(seq_path)}")
        print(f"==================================================", flush=True)

        try:
            main(
                start_idx=params["start_idx"],
                step_count=params["step_count"],
                input_dir=seq_path,
                output_dir=output_selected,
                max_frames=params["max_frames"],
                params=params
            )
        except Exception as e:
            print(f"❌ LỖI KHI XỬ LÝ SEQUENCE NÀY: {e}")
            import traceback
            traceback.print_exc()

    print("\n✅ TẤT CẢ ĐÃ HOÀN THÀNH!")
