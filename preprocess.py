#!/usr/bin/env python3
"""Shared Floor-LUT alignment, 3ch/5ch/6ch normalization, and USB camera utilities.

Kept free of top-level OpenCV/PyTorch imports so both:
  - system Python + ROS 2 (collect_dataset.py, live_infer.py)
  - ML virtualenv with PyTorch (train_5ch.py)
can import this exact same module and guarantee 100% identical preprocessing.
"""

import json
import socket
import struct
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_CALIB_PATH = REPO_DIR / "calib" / "calib_result.npz"
DEFAULT_FLOOR_LUT = REPO_DIR / "calib" / "floor_lut.npz"
DEFAULT_DATASET_DIR = REPO_DIR / "dataset"

CLASS_NAMES = ("no_water", "water")
LABEL_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

# Standard ImageNet statistics (RGB order) for MobileNetV2 transfer learning
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Fixed physical normalization constants (frame-independent so live == train!)
DEPTH_MAX_MM = np.float32(2000.0)
DEPTH_RESIDUAL_CLIP_MM = np.float32(60.0)
DEPTH_HEIGHT_CLIP_MM = np.float32(30.0)
AMP_RAW_MAX = np.float32(15000.0)
AMP_DIST3_MAX = np.float32(40.0)
LOG_U16_HALF = np.float32(np.log1p(65535.0) * 0.5)  # ~5.5451774 -> maps [0, 65535] to [-1, +1]

AMP_MODES = ("raw", "log", "dist3", "gauss", "gauss_x")
DEPTH_MODES = ("raw", "residual", "height")

_FLOOR_X_CACHE: Dict[str, np.ndarray] = {}
_FLOOR_HEIGHT_COEFF_CACHE: Dict[str, Tuple[np.ndarray, np.float32]] = {}
_GAUSS_KERNEL_CACHE: Dict[int, np.ndarray] = {}


def load_floor_x_mm(lut_path: Path = DEFAULT_FLOOR_LUT) -> np.ndarray:
    """Load cropped floor reference forward distance (mm) from floor_lut.npz (cached)."""
    key = str(Path(lut_path).resolve())
    if key not in _FLOOR_X_CACHE:
        d = np.load(lut_path, allow_pickle=True)
        x0, y0, x1, y1 = [int(v) for v in d["inscribed_crop"]]
        _FLOOR_X_CACHE[key] = (d["floor_x_m"][y0:y1, x0:x1].astype(np.float32) * np.float32(1000.0))
    return _FLOOR_X_CACHE[key]


def load_floor_height_coeffs(
    lut_path: Path = DEFAULT_FLOOR_LUT, calib_path: Path = DEFAULT_CALIB_PATH
) -> Tuple[np.ndarray, np.float32]:
    """Return cached (n_dot_r, plane_d_mm) so H_mm = depth_mm * n_dot_r + plane_d_mm."""
    key = f"{Path(lut_path).resolve()}|{Path(calib_path).resolve()}"
    if key not in _FLOOR_HEIGHT_COEFF_CACHE:
        fl = np.load(lut_path, allow_pickle=True)
        cb = np.load(calib_path, allow_pickle=True)
        x0, y0, x1, y1 = [int(v) for v in fl["inscribed_crop"]]
        ox = cb["ox_map"][y0:y1, x0:x1].astype(np.float32)
        oy = cb["oy_map"][y0:y1, x0:x1].astype(np.float32)
        n = fl["plane_n"].astype(np.float32).ravel()
        n_dot_r = (n[0] - n[1] * ox - n[2] * oy).astype(np.float32)
        d_mm = np.float32(float(fl["plane_d"]) * 1000.0)
        _FLOOR_HEIGHT_COEFF_CACHE[key] = (n_dot_r, d_mm)
    return _FLOOR_HEIGHT_COEFF_CACHE[key]


def _gaussian_kernel_1d(sigma: int) -> np.ndarray:
    if sigma not in _GAUSS_KERNEL_CACHE:
        radius = int(3 * sigma)
        xs = np.arange(-radius, radius + 1, dtype=np.float32)
        k = np.exp(-0.5 * (xs / float(sigma)) ** 2)
        k /= k.sum()
        _GAUSS_KERNEL_CACHE[sigma] = k
    return _GAUSS_KERNEL_CACHE[sigma]


def _gaussian_blur_1d_x_numpy(img: np.ndarray, sigma: int = 25) -> np.ndarray:
    """Fast pure-NumPy 1D horizontal-only Gaussian blur (same-distance floor reference)."""
    k = _gaussian_kernel_1d(sigma)
    r = k.size // 2
    pad_x = np.pad(img, ((0, 0), (r, r)), mode="reflect")
    h, w = img.shape
    s0, s1 = pad_x.strides
    win_x = np.lib.stride_tricks.as_strided(pad_x, shape=(h, w, k.size), strides=(s0, s1, s1))
    return np.tensordot(win_x, k, axes=([2], [0])).astype(np.float32)


def _gaussian_blur_2d_numpy(img: np.ndarray, sigma: int = 15) -> np.ndarray:
    """Fast pure-NumPy separable 2D Gaussian blur (bit-identical in .venv & system Python)."""
    k = _gaussian_kernel_1d(sigma)
    r = k.size // 2
    tmp = _gaussian_blur_1d_x_numpy(img, sigma=sigma)
    pad_y = np.pad(tmp, ((r, r), (0, 0)), mode="reflect")
    h, w = img.shape
    s0, s1 = pad_y.strides
    win_y = np.lib.stride_tricks.as_strided(pad_y, shape=(h, w, k.size), strides=(s0, s1, s0))
    return np.tensordot(win_y, k, axes=([2], [0])).astype(np.float32)


def _normalize_amp(amp_u16: np.ndarray, amp_mode: str, lut_path: Path = DEFAULT_FLOOR_LUT) -> np.ndarray:
    a = amp_u16.astype(np.float32)
    if amp_mode == "raw":
        return (np.clip(a, 0.0, AMP_RAW_MAX) / (AMP_RAW_MAX * np.float32(0.5))) - np.float32(1.0)
    if amp_mode == "log":
        return (np.log1p(a) / LOG_U16_HALF) - np.float32(1.0)
    if amp_mode == "dist3":
        d_m = load_floor_x_mm(lut_path) * np.float32(0.001)
        a_corr = a * (d_m * d_m * d_m)
        return (np.clip(a_corr, 0.0, AMP_DIST3_MAX) / (AMP_DIST3_MAX * np.float32(0.5))) - np.float32(1.0)
    if amp_mode == "gauss":
        bg = _gaussian_blur_2d_numpy(a, sigma=15)
        ratio = a / (bg + np.float32(1.0)) - np.float32(1.0)
        return np.clip(ratio / np.float32(0.25), -1.0, 1.0).astype(np.float32)
    if amp_mode == "gauss_x":
        bg = _gaussian_blur_1d_x_numpy(a, sigma=25)
        ratio = a / (bg + np.float32(1.0)) - np.float32(1.0)
        return np.clip(ratio / np.float32(0.25), -1.0, 1.0).astype(np.float32)
    raise ValueError(f"Unknown amp_mode={amp_mode!r}; expected one of {AMP_MODES}")


def _normalize_depth(depth_u16: np.ndarray, depth_mode: str, lut_path: Path = DEFAULT_FLOOR_LUT) -> np.ndarray:
    d = depth_u16.astype(np.float32)
    if depth_mode == "raw":
        return (np.clip(d, 0.0, DEPTH_MAX_MM) / (DEPTH_MAX_MM * np.float32(0.5))) - np.float32(1.0)
    if depth_mode == "residual":
        floor_mm = load_floor_x_mm(lut_path)
        valid = depth_u16 > 0
        diff = np.where(valid, d - floor_mm, np.float32(0.0))
        return np.clip(diff / DEPTH_RESIDUAL_CLIP_MM, -1.0, 1.0).astype(np.float32)
    if depth_mode == "height":
        n_dot_r, d_mm = load_floor_height_coeffs(lut_path)
        valid = depth_u16 > 0
        h_mm = np.where(valid, d * n_dot_r + d_mm, np.float32(0.0))
        return np.clip(h_mm / DEPTH_HEIGHT_CLIP_MM, -1.0, 1.0).astype(np.float32)
    raise ValueError(f"Unknown depth_mode={depth_mode!r}; expected one of {DEPTH_MODES}")

BUILTIN_CAM_KEYWORDS = (
    "lge",
    "integrated",
    "built-in",
    "ir-fhd",
    "ir camera",
    "facetime",
    "hd user facing",
    "chicony",
    "bison",
)


def build_model_input(
    rgb_bgr: np.ndarray,
    depth_u16: np.ndarray,
    amp_u16: np.ndarray,
    int_u16: Optional[np.ndarray] = None,
    channels: int = 5,
    amp_mode: str = "raw",
    depth_mode: str = "raw",
    lut_path: Path = DEFAULT_FLOOR_LUT,
) -> np.ndarray:
    """Convert aligned uint8 BGR + uint16 ToF maps into float32 (C, H, W) tensor.

    Supported channel modes:
      - 3: RGB (ImageNet normalized)
      - 4: RGB + Amplitude (no Depth — ablation)
      - 5: RGB + Depth + Amplitude
      - 6: RGB + Depth + Amplitude + Intensity

    Supported amp_mode:   'raw' | 'log' | 'dist3' | 'gauss'
    Supported depth_mode: 'raw' | 'residual' (depth - floor_x_m)
    """
    if channels not in (3, 4, 5, 6):
        raise ValueError(f"Unsupported channels={channels}; expected 3, 4, 5, or 6")

    # OpenCV BGR -> RGB, [0, 1], ImageNet standardized
    rgb = rgb_bgr[..., ::-1].astype(np.float32) * np.float32(1.0 / 255.0)
    rgb_chw = (np.transpose(rgb, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD
    if channels == 3:
        return np.ascontiguousarray(rgb_chw, dtype=np.float32)

    amp_norm = _normalize_amp(amp_u16, amp_mode=amp_mode, lut_path=lut_path)
    if channels == 4:
        out = np.concatenate([rgb_chw, amp_norm[None, ...]], axis=0)
        return np.ascontiguousarray(out, dtype=np.float32)

    depth_norm = _normalize_depth(depth_u16, depth_mode=depth_mode, lut_path=lut_path)
    if channels == 5:
        out = np.concatenate([rgb_chw, depth_norm[None, ...], amp_norm[None, ...]], axis=0)
        return np.ascontiguousarray(out, dtype=np.float32)

    if int_u16 is None:
        raise ValueError("channels=6 requires intensity array")
    int_norm = _normalize_amp(int_u16, amp_mode=amp_mode, lut_path=lut_path)
    out = np.concatenate(
        [rgb_chw, depth_norm[None, ...], amp_norm[None, ...], int_norm[None, ...]], axis=0
    )
    return np.ascontiguousarray(out, dtype=np.float32)


class FloorLutAligner:
    """Zero-wobble RGB->Lite aligner using pre-fitted calib/floor_lut.npz (<0.5 ms/frame)."""

    def __init__(self, lut_path: Path = DEFAULT_FLOOR_LUT, rgb_size: Tuple[int, int] = (1280, 960)):
        if not lut_path.exists():
            raise FileNotFoundError(
                f"Floor LUT not found: {lut_path}. Run calib_live_overlay.py and press 'g' on a flat floor."
            )
        d = np.load(lut_path, allow_pickle=True)
        self.lut_path = Path(lut_path)
        self.rgb_w, self.rgb_h = rgb_size
        self.aa_w, self.aa_h = self.rgb_w // 4, self.rgb_h // 4  # 320x240 anti-aliased pre-resize

        x0, y0, x1, y1 = [int(v) for v in d["inscribed_crop"]]
        self.crop = (x0, y0, x1, y1)
        self.out_w = x1 - x0
        self.out_h = y1 - y0

        u_full = d["floor_u_map"].astype(np.float32)[y0:y1, x0:x1]
        v_full = d["floor_v_map"].astype(np.float32)[y0:y1, x0:x1]
        valid = d["floor_rgb_valid"].astype(bool)[y0:y1, x0:x1]

        sx = np.float32(self.aa_w / self.rgb_w)
        sy = np.float32(self.aa_h / self.rgb_h)
        self._u_aa = np.where(valid, u_full * sx, np.float32(-10.0)).astype(np.float32)
        self._v_aa = np.where(valid, v_full * sy, np.float32(-10.0)).astype(np.float32)

        self.height_cm = float(d["height_cm"]) if "height_cm" in d else 0.0
        self.tilt_deg = float(d["tilt_deg"]) if "tilt_deg" in d else 0.0
        self.roll_deg = float(d["roll_deg"]) if "roll_deg" in d else 0.0

    def align(
        self,
        rgb_bgr: np.ndarray,
        depth_u16: np.ndarray,
        amp_u16: np.ndarray,
        int_u16: Optional[np.ndarray] = None,
        conf_arr: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        import cv2

        rgb_aa = cv2.resize(rgb_bgr, (self.aa_w, self.aa_h), interpolation=cv2.INTER_AREA)
        rgb_aligned = cv2.remap(
            rgb_aa,
            self._u_aa,
            self._v_aa,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        x0, y0, x1, y1 = self.crop
        out = {
            "rgb": rgb_aligned,
            "depth": depth_u16[y0:y1, x0:x1].copy(),
            "amplitude": amp_u16[y0:y1, x0:x1].copy(),
        }
        if int_u16 is not None:
            out["intensity"] = int_u16[y0:y1, x0:x1].copy()
        if conf_arr is not None:
            out["confidence"] = conf_arr[y0:y1, x0:x1].copy()
        return out


def list_v4l2_devices() -> List[Tuple[int, str]]:
    """Return sorted list of (video_index, device_name) from Linux sysfs."""
    devs: List[Tuple[int, str]] = []
    v4l_root = Path("/sys/class/video4linux")
    if not v4l_root.exists():
        return devs
    for p in sorted(v4l_root.glob("video*")):
        suffix = p.name.replace("video", "")
        if not suffix.isdigit():
            continue
        idx = int(suffix)
        name_file = p / "name"
        name = name_file.read_text(encoding="utf-8", errors="ignore").strip() if name_file.exists() else ""
        devs.append((idx, name))
    devs.sort(key=lambda t: t[0])
    return devs


def _try_open_camera(idx: int, width: int, height: int, fps: int):
    import cv2

    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    # Retry a few frames for slow USB controllers on cold start
    for _ in range(5):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap
    cap.release()
    return None


def _is_wsl() -> bool:
    p = Path("/proc/version")
    if not p.exists():
        return False
    return "microsoft" in p.read_text(encoding="utf-8", errors="ignore").lower()


def _wsl_host_ips() -> List[str]:
    """Return candidate Windows host IPv4 addresses reachable from WSL2 (pure Python)."""
    ips: List[str] = []
    route_file = Path("/proc/net/route")
    if route_file.exists():
        for line in route_file.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "00000000":
                try:
                    gw_ip = socket.inet_ntoa(struct.pack("<L", int(parts[2], 16)))
                    if gw_ip not in ips:
                        ips.append(gw_ip)
                except Exception:
                    pass
    resolv = Path("/etc/resolv.conf")
    if resolv.exists():
        for line in resolv.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == "nameserver":
                ip = parts[1]
                if not ip.startswith("127.") and not ip.startswith("10.255.255.") and ip not in ips:
                    ips.append(ip)
    return ips


def _normalize_bridge_video_url(url: str) -> str:
    u = url.strip()
    if not u.startswith(("http://", "https://")):
        u = "http://" + u
    u_no_slash = u.rstrip("/")
    # If caller passed just http://host:port, default to /video
    if u_no_slash.count("/") == 2:
        return u_no_slash + "/video"
    return u


def discover_camera_bridge_url(port: int = 5000, timeout_s: float = 0.6) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Probe localhost and WSL2 Windows host gateway for a running win_cam_bridge.py server."""
    hosts = ["127.0.0.1"] + [ip for ip in _wsl_host_ips() if ip != "127.0.0.1"]
    for host in hosts:
        health_url = f"http://{host}:{port}/health"
        try:
            with urllib.request.urlopen(health_url, timeout=timeout_s) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    if isinstance(data, dict) and data.get("ok"):
                        return f"http://{host}:{port}/video", data
        except Exception:
            continue
    return None


class HttpMjpegCapture:
    """Low-latency HTTP MJPEG reader (drop-in replacement for cv2.VideoCapture).

    Drains the MJPEG stream in a background thread and keeps ONLY the newest JPEG frame,
    avoiding the multi-frame buffering lag of OpenCV/FFmpeg HTTP capture.
    """

    def __init__(self, url: str, startup_timeout_s: float = 3.5):
        self.url = _normalize_bridge_video_url(url)
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self._last_read_seq = 0
        self._last_error = ""
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

        deadline = time.monotonic() + startup_timeout_s
        with self._cond:
            while self._seq == 0 and not self._stop.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=rem)

    def _publish(self, jpeg_bytes: bytes):
        with self._cond:
            self._jpeg = jpeg_bytes
            self._seq += 1
            self._cond.notify_all()

    def _reader_loop(self):
        while not self._stop.is_set():
            try:
                req = urllib.request.Request(self.url, headers={"Cache-Control": "no-cache"})
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    buf = bytearray()
                    while not self._stop.is_set():
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        # Extract all complete JPEG frames in buffer and keep the newest
                        newest: Optional[bytes] = None
                        while True:
                            soi = buf.find(b"\xff\xd8")
                            if soi < 0:
                                if len(buf) > 4096:
                                    del buf[:-2]
                                break
                            if soi > 0:
                                del buf[:soi]
                            eoi = buf.find(b"\xff\xd9", 2)
                            if eoi < 0:
                                break
                            newest = bytes(buf[: eoi + 2])
                            del buf[: eoi + 2]
                        if newest is not None:
                            self._publish(newest)
            except Exception as exc:
                self._last_error = str(exc)
                if not self._stop.is_set():
                    time.sleep(0.25)

    def isOpened(self) -> bool:
        return (not self._stop.is_set()) and (self._seq > 0)

    def read(self, timeout_s: float = 3.0) -> Tuple[bool, Optional[np.ndarray]]:
        import cv2

        with self._cond:
            if self._seq == self._last_read_seq and not self._stop.is_set():
                self._cond.wait_for(lambda: self._seq != self._last_read_seq or self._stop.is_set(), timeout=timeout_s)
            if self._stop.is_set() or self._jpeg is None:
                return False, None
            jpeg = self._jpeg
            self._last_read_seq = self._seq

        arr = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return False, None
        return True, frame

    def release(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.5)


def open_usb_camera(
    camera_idx: Optional[int] = None,
    width: int = 1280,
    height: int = 960,
    fps: int = 30,
    camera_url: Optional[str] = None,
) -> Tuple[Any, int, str]:
    """Open the external USB RGB camera (auto-detecting V4L2 or Windows WSL2 HTTP bridge)."""
    if camera_url:
        if camera_url.strip().lower() == "auto":
            found = discover_camera_bridge_url()
            if found is None:
                tried = ["127.0.0.1"] + [ip for ip in _wsl_host_ips() if ip != "127.0.0.1"]
                tried_str = ", ".join(f"http://{h}:5000" for h in tried)
                raise RuntimeError(
                    f"Windows camera bridge not found (probed: {tried_str}). "
                    f"Start `python win_cam_bridge.py` on Windows and allow Windows Firewall for port 5000."
                )
            video_url, info = found
        else:
            video_url = _normalize_bridge_video_url(camera_url)
            info = {}
        cap = HttpMjpegCapture(video_url)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to receive frames from camera bridge: {video_url}")
        cam_note = f"cam {info['camera']}" if "camera" in info else "MJPEG"
        return cap, -1, f"HTTP Bridge ({video_url}, {cam_note})"

    devs = list_v4l2_devices()
    dev_map = dict(devs)

    if camera_idx is not None:
        cap = _try_open_camera(camera_idx, width, height, fps)
        if cap is None:
            raise RuntimeError(f"Failed to open /dev/video{camera_idx} ({dev_map.get(camera_idx, 'unknown')})")
        return cap, camera_idx, dev_map.get(camera_idx, f"video{camera_idx}")

    # Priority 1: explicit "usb camera" (matches our rig's external USB camera on ANY laptop brand)
    # Priority 2: other non-builtin cameras
    # Priority 3: built-in laptop webcams (last resort)
    preferred: List[Tuple[int, str]] = []
    external: List[Tuple[int, str]] = []
    fallback: List[Tuple[int, str]] = []
    for idx, name in devs:
        low = name.lower()
        if "usb camera" in low or "usb2.0" in low:
            preferred.append((idx, name))
        elif any(k in low for k in BUILTIN_CAM_KEYWORDS) or "webcam" in low or "easycamera" in low:
            fallback.append((idx, name))
        else:
            external.append((idx, name))

    for group in (preferred, external, fallback):
        for idx, name in group:
            cap = _try_open_camera(idx, width, height, fps)
            if cap is not None:
                return cap, idx, name

    # Fallback: auto-discover Windows-to-WSL2 HTTP camera bridge (win_cam_bridge.py)
    bridge = discover_camera_bridge_url()
    if bridge is not None:
        video_url, info = bridge
        cap = HttpMjpegCapture(video_url)
        if cap.isOpened():
            cam_note = f"cam {info['camera']}" if "camera" in info else "MJPEG"
            return cap, -1, f"HTTP Bridge ({video_url}, {cam_note})"
        cap.release()

    listed = ", ".join(f"/dev/video{i} ({n})" for i, n in devs) or "none found"
    if _is_wsl():
        tried = ["127.0.0.1"] + [ip for ip in _wsl_host_ips() if ip != "127.0.0.1"]
        tried_str = ", ".join(f"http://{h}:5000" for h in tried)
        raise RuntimeError(
            f"WSL2 environment detected with no /dev/video* camera and no Windows bridge reachable "
            f"(probed: {tried_str}).\n"
            f"1) On Windows PowerShell/CMD, run:  python win_cam_bridge.py\n"
            f"2) Allow Windows Firewall (Private + Public) for Python / port 5000, then retry."
        )
    raise RuntimeError(
        f"No working USB RGB camera found (detected devices: {listed}). "
        f"Plug in the USB camera or pass --camera <N>."
    )


def colorize_amp(amp_u16: np.ndarray, mode: str = "p1_99") -> np.ndarray:
    import cv2

    valid = (amp_u16 > 0) & (amp_u16 < 65535)
    u8 = np.zeros(amp_u16.shape, dtype=np.uint8)
    if np.any(valid):
        vals = amp_u16[valid].astype(np.float32)
        if mode == "log":
            hi_v = max(float(np.percentile(vals, 99.5)), 1.0)
            logged = np.log1p(np.minimum(amp_u16.astype(np.float32), hi_v))
            lo = float(np.percentile(logged[valid], 1))
            hi = max(float(logged[valid].max()), lo + 1e-6)
            scaled = np.clip((logged - lo) / (hi - lo), 0.0, 1.0)
        else:
            lo = float(np.percentile(vals, 1))
            hi = max(float(np.percentile(vals, 99)), lo + 1.0)
            scaled = np.clip((amp_u16.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
        u8 = (scaled * 255.0).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)


def colorize_depth(depth_u16: np.ndarray) -> np.ndarray:
    import cv2

    valid = depth_u16 > 0
    u8 = np.zeros(depth_u16.shape, dtype=np.uint8)
    if np.any(valid):
        vals = depth_u16[valid].astype(np.float32)
        lo = float(np.percentile(vals, 2))
        hi = max(float(np.percentile(vals, 98)), lo + 50.0)
        scaled = np.clip((depth_u16.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
        u8[valid] = (scaled[valid] * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~valid] = 0
    return vis
