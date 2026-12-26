#!/usr/bin/env python3
"""Clean 5-channel (RGB + Depth + Amplitude) water dataset collector.

Displays a clean 2x2 non-overlapping grid:
  [RGB (218x160)]                  | [Amp (Grayscale, sqrt gamma)]
  [Amp 2D Gauss (Grayscale)]       | [Depth]

Saved data (.npz) is ALWAYS 100% untouched RAW (uint8 RGB + uint16 Depth/Amp/Int),
aligned via calib/floor_lut.npz with nearest-timestamp RGB-Lite matching.

Keys (5 keys only):
  1       : Set label = no_water
  2       : Set label = water
  SPACE   : Capture 1 sample
  z       : Undo last captured sample
  q / ESC : Quit
"""

import argparse
import csv
import getpass
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from preprocess import (
    CLASS_NAMES,
    DEFAULT_DATASET_DIR,
    DEFAULT_FLOOR_LUT,
    FloorLutAligner,
    colorize_depth,
    open_usb_camera,
)


@dataclass
class FrameSample:
    received_ns: int
    stamp_ns: int
    data: np.ndarray


def sanitize_tag(text: str, fallback: str = "default") -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_").lower()
    return clean[:24] if clean else fallback


def decode_ros_image_u16(msg: Image, slot: str) -> FrameSample:
    """Decode ROS 2 Image strictly enforcing 16-bit RAW (mono16) for Depth/Amp/Int."""
    enc = msg.encoding.lower()
    if enc != "mono16":
        raise ValueError(
            f"Expected 16-bit RAW ('mono16') on {slot}, got {msg.encoding!r}. "
            f"Check HYBO Lite driver DATA_OUTPUT config."
        )
    dtype = np.dtype(">u2" if msg.is_bigendian else "<u2")
    arr = np.ndarray(
        (msg.height, msg.width), dtype=dtype, buffer=msg.data, strides=(msg.step, 2)
    ).astype(np.uint16, copy=True)
    stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
    return FrameSample(time.monotonic_ns(), stamp_ns, arr)


def decode_ros_confidence(msg: Image) -> FrameSample:
    """Decode confidence/image_raw preserving native mono16 (RAW_16) or mono8 (MASK_1)."""
    enc = msg.encoding.lower()
    if enc == "mono16":
        dtype = np.dtype(">u2" if msg.is_bigendian else "<u2")
        arr = np.ndarray(
            (msg.height, msg.width), dtype=dtype, buffer=msg.data, strides=(msg.step, 2)
        ).astype(np.uint16, copy=True)
    elif enc == "mono8":
        arr = np.ndarray(
            (msg.height, msg.width), dtype=np.uint8, buffer=msg.data, strides=(msg.step, 1)
        ).copy()
    else:
        raise ValueError(f"Unsupported confidence encoding {msg.encoding!r}; expected 'mono16' or 'mono8'")
    stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
    return FrameSample(time.monotonic_ns(), stamp_ns, arr)


def discover_lite_prefix(node: Node, timeout_s: float = 6.0) -> Optional[str]:
    deadline = time.monotonic() + timeout_s
    pat = re.compile(r"^(/ilidar_lite_[^/]+)/(?:depth|amplitude|intensity|info)")
    while time.monotonic() < deadline:
        found = set()
        for name, _ in node.get_topic_names_and_types():
            m = pat.match(name)
            if m:
                found.add(m.group(1))
        if found:
            return sorted(found)[0]
        time.sleep(0.2)
    return None


class LiteCollectorSub(Node):
    def __init__(self, prefix: str):
        super().__init__("water_dataset_collector")
        self.prefix = prefix.rstrip("/")
        self._lock = Lock()
        self._bufs = {k: deque(maxlen=20) for k in ("depth", "amplitude", "intensity", "confidence")}
        for slot in ("depth", "amplitude", "intensity", "confidence"):
            self.create_subscription(
                Image,
                f"{self.prefix}/{slot}/image_raw",
                lambda m, s=slot: self._on_img(s, m),
                qos_profile_sensor_data,
            )

    def _on_img(self, slot: str, msg: Image):
        try:
            sample = decode_ros_confidence(msg) if slot == "confidence" else decode_ros_image_u16(msg, slot)
            with self._lock:
                self._bufs[slot].append(sample)
        except Exception as exc:
            self.get_logger().error(f"{slot} decode error: {exc}")

    def synced_snapshot(self, target_ns: Optional[int] = None) -> Optional[Dict[str, FrameSample]]:
        """Return timestamp-synced Lite bundle closest in receipt time to target_ns (RGB)."""
        with self._lock:
            if not self._bufs["depth"] or not self._bufs["amplitude"]:
                return None
            req = [k for k in ("depth", "amplitude", "intensity", "confidence") if self._bufs[k]]
            common = set.intersection(*(set(s.stamp_ns for s in self._bufs[k]) for k in req))
            if common:
                # Build candidate bundles for every synced ROS timestamp
                if target_ns is None:
                    best_stamp = max(common)
                else:
                    # Pick the synced Lite bundle whose receipt time is closest to RGB receipt time
                    best_stamp = min(
                        common,
                        key=lambda st: min(
                            abs(s.received_ns - target_ns) for s in self._bufs["amplitude"] if s.stamp_ns == st
                        ),
                    )
                out = {}
                for k in req:
                    for s in reversed(self._bufs[k]):
                        if s.stamp_ns == best_stamp:
                            out[k] = s
                            break
                return out
            # Fallback if topics haven't aligned yet
            return {k: self._bufs[k][-1] for k in req}


MANIFEST_FIELDS = [
    "sample_id",
    "label",
    "user",
    "scene",
    "timestamp",
    "height",
    "width",
    "rgb_src_wh",
    "rgb_to_lite_ms",
    "depth_valid_pct",
    "amp_median",
    "conf_dtype",
    "lite_stamp_ns",
    "npz_relpath",
]


def rewrite_manifest(manifest_path: Path, rows: List[Dict[str, str]]):
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_manifest(manifest_path: Path) -> List[Dict[str, str]]:
    if not manifest_path.exists():
        return []
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def count_existing(out_dir: Path) -> Dict[str, int]:
    counts = {}
    for cls in CLASS_NAMES:
        d = out_dir / cls
        counts[cls] = len(list(d.glob("*.npz"))) if d.exists() else 0
    return counts


def render_amp_gray(amp_u16: np.ndarray) -> np.ndarray:
    """Natural grayscale IR view using gentle sqrt gamma (keeps far floor visible + water contrast)."""
    a = amp_u16.astype(np.float32)
    valid = (amp_u16 > 0) & (amp_u16 < 65535)
    if np.any(valid):
        s = np.sqrt(a)
        lo = float(np.percentile(s[valid], 1))
        hi = max(float(np.percentile(s[valid], 99)), lo + 1.0)
        u8 = (np.clip((s - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        u8 = np.zeros(amp_u16.shape, dtype=np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def render_amp_gauss_gray_full(amp_raw_u16: np.ndarray, crop: Tuple[int, int, int, int]) -> np.ndarray:
    """Apply 2D Gaussian ratio on FULL 320x240 raw Amplitude first, crop to 218x160, show in grayscale."""
    a = amp_raw_u16.astype(np.float32)
    bg = cv2.GaussianBlur(a, (0, 0), sigmaX=15, sigmaY=15)
    ratio = a / (bg + np.float32(1.0)) - np.float32(1.0)
    x0, y0, x1, y1 = crop
    r_crop = ratio[y0:y1, x0:x1]
    u8 = (np.clip((r_crop + 0.25) / 0.50, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def make_preview_panels(
    aligned: Dict[str, np.ndarray], amp_raw: np.ndarray, crop: Tuple[int, int, int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (2x2 live display 872x640, compact 2x2 preview 436x320) — NO blending."""
    rgb = aligned["rgb"]
    amp_raw_g = render_amp_gray(aligned["amplitude"])
    amp_gauss_g = render_amp_gauss_gray_full(amp_raw, crop)
    dep_v = colorize_depth(aligned["depth"])

    compact = np.vstack([np.hstack([rgb, amp_raw_g]), np.hstack([amp_gauss_g, dep_v])])

    pw, ph = 436, 320
    items = [
        (rgb, f"RGB ({rgb.shape[1]}x{rgb.shape[0]})"),
        (amp_raw_g, "Amp (Grayscale)"),
        (amp_gauss_g, "Amp 2D Gauss (Grayscale)"),
        (dep_v, "Depth"),
    ]
    tiles = []
    for img, lbl in items:
        up = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(up, (0, 0), (pw, 28), (0, 0, 0), -1)
        cv2.putText(up, lbl, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(up)
    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    return grid, compact


def main():
    parser = argparse.ArgumentParser(description="Collect aligned 5-channel water/no_water dataset.")
    parser.add_argument("--user", default=getpass.getuser(), help="Collector name tag (prevents filename collisions)")
    parser.add_argument("--scene", default="default", help="Floor/lighting tag, e.g. tile_bright, carpet_dark")
    parser.add_argument("--out", type=Path, default=DEFAULT_DATASET_DIR, help="Output dataset directory")
    parser.add_argument("--floor-lut", type=Path, default=DEFAULT_FLOOR_LUT, help="Path to calib/floor_lut.npz")
    parser.add_argument("--camera", type=int, default=None, help="Override /dev/video<N> (auto-detects USB cam if omitted)")
    parser.add_argument("--camera-url", default=None, help="Windows camera bridge URL for WSL2 (e.g. http://127.0.0.1:5000/video or 'auto')")
    parser.add_argument("--topic-prefix", default="", help="Auto-discovers /ilidar_lite_* if omitted")
    parser.add_argument("--no-raw-rgb", action="store_true", help="Skip saving full-res 1280x960 raw RGB JPG (default: saved)")
    args = parser.parse_args()
    save_raw_rgb = not args.no_raw_rgb

    user_tag = sanitize_tag(args.user, fallback="user")
    scene_tag = sanitize_tag(args.scene, fallback="default")
    aligner = FloorLutAligner(args.floor_lut)

    out_dir: Path = args.out
    for cls in CLASS_NAMES:
        (out_dir / cls).mkdir(parents=True, exist_ok=True)
        (out_dir / "previews" / cls).mkdir(parents=True, exist_ok=True)
    if save_raw_rgb:
        for cls in CLASS_NAMES:
            (out_dir / "raw_rgb" / cls).mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.csv"
    manifest_rows = load_manifest(manifest_path)
    counts = count_existing(out_dir)

    cap, cam_idx, cam_name = open_usb_camera(args.camera, camera_url=args.camera_url)
    ok_chk, frm_chk = cap.read()
    cam_label = f"/dev/video{cam_idx} ({cam_name})" if cam_idx >= 0 else cam_name
    if not ok_chk or frm_chk is None:
        cap.release()
        raise SystemExit(f"Cannot read test frame from {cam_label}")
    src_h, src_w = frm_chk.shape[:2]
    print(f"[CAMERA] Opened {cam_label} | actual={src_w}x{src_h}")
    if (src_w, src_h) != (aligner.rgb_w, aligner.rgb_h):
        print(
            f"[WARN] Camera resolution {src_w}x{src_h} != expected {aligner.rgb_w}x{aligner.rgb_h}. "
            f"Check USB camera (--camera <N>); frames will be resized to {aligner.rgb_w}x{aligner.rgb_h} for LUT alignment."
        )

    rclpy.init()
    prefix = args.topic_prefix.strip()
    if not prefix:
        probe = Node("water_collector_probe")
        print("[ROS2]   Searching for /ilidar_lite_* ...")
        prefix = discover_lite_prefix(probe, timeout_s=6.0)
        probe.destroy_node()
        if not prefix:
            cap.release()
            rclpy.shutdown()
            raise SystemExit(
                "No /ilidar_lite_* topic found. Start the HYBO driver first:\n"
                "  ros2 launch ilidar_lite_ros2 lite.launch.py"
            )

    node = LiteCollectorSub(prefix)
    ros_thread = Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    print(f"[READY]  Lite={prefix} | Output={out_dir} | User={user_tag} | Scene={scene_tag}")
    print(f"[LUT]    {aligner.out_w}x{aligner.out_h} (h={aligner.height_cm:.1f}cm, tilt={aligner.tilt_deg:.1f}deg)")
    print(f"[COUNT]  Existing: no_water={counts['no_water']}, water={counts['water']}")
    print("Keys: [1]=no_water | [2]=water | [SPACE]=save 1 | [z]=undo | [q/ESC]=quit")

    win_name = "Water Dataset Collector"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    label = "no_water"
    flash_until = 0.0
    seq = 1
    history: List[Tuple[str, Path, Path, Optional[Path]]] = []
    status_msg = "Ready. Press [1]=no_water, [2]=water, [SPACE]=save, [z]=undo"

    def save_sample(
        rgb_raw: np.ndarray,
        rgb_ns: int,
        snap: Dict[str, FrameSample],
        aligned: Dict[str, np.ndarray],
        compact: np.ndarray,
    ):
        nonlocal seq, flash_until, status_msg
        now_dt = datetime.now()
        ts = now_dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        sample_id = f"{ts}_{user_tag}_{scene_tag}_{seq:04d}"
        seq += 1

        dt_ms = (snap["amplitude"].received_ns - rgb_ns) / 1e6
        npz_path = out_dir / label / f"{sample_id}.npz"
        prev_path = out_dir / "previews" / label / f"{sample_id}.jpg"
        raw_rgb_path: Optional[Path] = None

        save_dict = {
            "rgb_aligned": aligned["rgb"],
            "depth_aligned": aligned["depth"],
            "amplitude_aligned": aligned["amplitude"],
            "depth_raw": snap["depth"].data,
            "amplitude_raw": snap["amplitude"].data,
            "label": label,
            "user": user_tag,
            "scene": scene_tag,
            "rgb_to_lite_ms": np.float32(dt_ms),
            "lite_stamp_ns": np.int64(snap["amplitude"].stamp_ns),
        }
        if "intensity" in aligned and "intensity" in snap:
            save_dict["intensity_aligned"] = aligned["intensity"]
            save_dict["intensity_raw"] = snap["intensity"].data
        if "confidence" in aligned and "confidence" in snap:
            save_dict["confidence_aligned"] = aligned["confidence"]
            save_dict["confidence_raw"] = snap["confidence"].data

        np.savez_compressed(npz_path, **save_dict)
        cv2.imwrite(str(prev_path), compact, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if save_raw_rgb:
            raw_rgb_path = out_dir / "raw_rgb" / label / f"{sample_id}.jpg"
            cv2.imwrite(str(raw_rgb_path), rgb_raw, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        d_al = aligned["depth"]
        a_al = aligned["amplitude"]
        row = {
            "sample_id": sample_id,
            "label": label,
            "user": user_tag,
            "scene": scene_tag,
            "timestamp": now_dt.isoformat(timespec="milliseconds"),
            "height": str(d_al.shape[0]),
            "width": str(d_al.shape[1]),
            "rgb_src_wh": f"{rgb_raw.shape[1]}x{rgb_raw.shape[0]}",
            "rgb_to_lite_ms": f"{dt_ms:+.1f}",
            "depth_valid_pct": f"{float((d_al > 0).mean() * 100.0):.1f}",
            "amp_median": f"{float(np.median(a_al)):.0f}",
            "conf_dtype": str(snap["confidence"].data.dtype) if "confidence" in snap else "none",
            "lite_stamp_ns": str(snap["amplitude"].stamp_ns),
            "npz_relpath": str(npz_path.relative_to(out_dir)),
        }
        manifest_rows.append(row)
        rewrite_manifest(manifest_path, manifest_rows)

        counts[label] += 1
        history.append((label, npz_path, prev_path, raw_rgb_path))
        flash_until = time.monotonic() + 0.12
        status_msg = f"SAVED [{label.upper()}] dt={dt_ms:+.1f}ms | no_water={counts['no_water']}, water={counts['water']}"
        print(f"[SAVED] {label:8s} | total={counts['no_water']+counts['water']:4d} | dt={dt_ms:+5.1f}ms | {npz_path.name}")

    def undo_last():
        nonlocal status_msg
        if not history:
            status_msg = "Nothing to undo in this session."
            return
        lbl, npz_p, prev_p, raw_p = history.pop()
        for p in (npz_p, prev_p, raw_p):
            if p is not None and p.exists():
                p.unlink()
        if manifest_rows:
            manifest_rows.pop()
            rewrite_manifest(manifest_path, manifest_rows)
        counts[lbl] = max(0, counts[lbl] - 1)
        status_msg = f"UNDONE [{lbl.upper()}] {npz_p.name} (no_water={counts['no_water']}, water={counts['water']})"
        print(f"[UNDO]  Removed {npz_p.name}")

    try:
        while True:
            ok, rgb_raw = cap.read()
            if not ok:
                print("USB RGB read failed.")
                break
            rgb_ns = time.monotonic_ns()
            snap = node.synced_snapshot(target_ns=rgb_ns)
            now = time.monotonic()

            if snap is None:
                wait = cv2.resize(rgb_raw, (800, 600), interpolation=cv2.INTER_AREA)
                cv2.putText(wait, "Waiting for HYBO Lite ROS 2 frames...", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imshow(win_name, wait)
                if (cv2.waitKey(10) & 0xFF) in (ord("q"), 27):
                    break
                continue

            rgb_for_lut = (
                rgb_raw
                if (rgb_raw.shape[1], rgb_raw.shape[0]) == (aligner.rgb_w, aligner.rgb_h)
                else cv2.resize(rgb_raw, (aligner.rgb_w, aligner.rgb_h), interpolation=cv2.INTER_AREA)
            )
            depth = snap["depth"].data
            amp = snap["amplitude"].data
            inten = snap["intensity"].data if "intensity" in snap else None
            conf = snap["confidence"].data if "confidence" in snap else None
            aligned = aligner.align(rgb_for_lut, depth, amp, inten, conf)
            panels, compact = make_preview_panels(aligned, amp, aligner.crop)

            w = panels.shape[1]
            top_bar = np.zeros((54, w, 3), dtype=np.uint8)
            if label == "water":
                top_bar[:] = (20, 40, 190)
                lbl_txt = "LABEL: [2] WATER"
            else:
                top_bar[:] = (130, 95, 20)
                lbl_txt = "LABEL: [1] NO_WATER"
            dt_live_ms = (snap["amplitude"].received_ns - rgb_ns) / 1e6
            cnt_txt = f"no_water: {counts['no_water']}  |  water: {counts['water']}  |  total: {counts['no_water'] + counts['water']}"
            cv2.putText(top_bar, f"{lbl_txt}  ({dt_live_ms:+.0f}ms)", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(top_bar, cnt_txt, (w - 415, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 255, 240), 2, cv2.LINE_AA)

            bot_bar = np.full((52, w, 3), 26, dtype=np.uint8)
            cv2.putText(bot_bar, f"User:{user_tag}  Scene:{scene_tag}  |  {status_msg}", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 255, 190), 1, cv2.LINE_AA)
            cv2.putText(
                bot_bar,
                "Keys:  [1] NO_WATER   |   [2] WATER   |   [SPACE] Save 1   |   [z] Undo   |   [q/ESC] Quit",
                (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA,
            )

            frame_vis = np.vstack([top_bar, panels, bot_bar])
            if now < flash_until:
                cv2.rectangle(frame_vis, (2, 2), (frame_vis.shape[1] - 3, frame_vis.shape[0] - 3), (255, 255, 255), 6)

            cv2.imshow(win_name, frame_vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("1"):
                label = "no_water"
                status_msg = "Switched to NO_WATER"
            elif key == ord("2"):
                label = "water"
                status_msg = "Switched to WATER"
            elif key == 32:  # SPACE
                save_sample(rgb_raw, rgb_ns, snap, aligned, compact)
            elif key == ord("z"):
                undo_last()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        ros_thread.join(timeout=1.0)
        print(f"\n[DONE] Saved dataset in {out_dir}: no_water={counts['no_water']}, water={counts['water']}")


if __name__ == "__main__":
    main()
