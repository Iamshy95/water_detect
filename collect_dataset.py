#!/usr/bin/env python3
"""Team-ready 5-channel (RGB + Depth + Amplitude) water dataset collector.

Uses calib/floor_lut.npz to capture zero-wobble aligned 218x160 samples from
USB RGB camera + HYBO iTFS-LITE-3 (ROS 2) with collision-free filenames for
easy merging across teammates via Google Drive.

Keys:
  1       : Set label = no_water (blue/teal banner)
  2       : Set label = water    (red/orange banner)
  SPACE   : Capture 1 sample now
  a       : Toggle Auto-Capture (every --interval seconds)
  z       : Undo last captured sample (deletes npz + preview + csv row)
  c       : Toggle Amplitude preview scaling (p1_99 / log)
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
    colorize_amp,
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


def decode_ros_image(msg: Image) -> FrameSample:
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
        raise ValueError(f"Unsupported ROS Image encoding: {msg.encoding!r}")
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
        self._bufs = {k: deque(maxlen=15) for k in ("depth", "amplitude", "intensity")}
        for slot in ("depth", "amplitude", "intensity"):
            self.create_subscription(
                Image,
                f"{self.prefix}/{slot}/image_raw",
                lambda m, s=slot: self._on_img(s, m),
                qos_profile_sensor_data,
            )

    def _on_img(self, slot: str, msg: Image):
        try:
            sample = decode_ros_image(msg)
            with self._lock:
                self._bufs[slot].append(sample)
        except Exception as exc:
            self.get_logger().error(f"{slot} decode error: {exc}")

    def synced_snapshot(self) -> Optional[Dict[str, FrameSample]]:
        with self._lock:
            if not self._bufs["depth"] or not self._bufs["amplitude"]:
                return None
            req = [k for k in ("depth", "amplitude", "intensity") if self._bufs[k]]
            common = set.intersection(*(set(s.stamp_ns for s in self._bufs[k]) for k in req))
            if common:
                best = max(common)
                out = {}
                for k in req:
                    for s in reversed(self._bufs[k]):
                        if s.stamp_ns == best:
                            out[k] = s
                            break
                return out
            return {k: self._bufs[k][-1] for k in req}


MANIFEST_FIELDS = [
    "sample_id",
    "label",
    "user",
    "scene",
    "timestamp",
    "height",
    "width",
    "depth_valid_pct",
    "amp_median",
    "lite_stamp_ns",
    "npz_relpath",
]


def rewrite_manifest(manifest_path: Path, rows: List[Dict[str, str]]):
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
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


def make_preview_panels(aligned: Dict[str, np.ndarray], amp_scale: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (3-panel display image 1260x315, compact preview image 654x160)."""
    rgb = aligned["rgb"]
    amp_vis = colorize_amp(aligned["amplitude"], mode=amp_scale)
    dep_vis = colorize_depth(aligned["depth"])

    amp_ov = cv2.addWeighted(rgb, 0.50, amp_vis, 0.50, 0)
    dep_ov = cv2.addWeighted(rgb, 0.55, dep_vis, 0.45, 0)
    compact = np.hstack([rgb, amp_ov, dep_ov])

    pw, ph = 420, 308
    p_rgb = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_LINEAR)
    p_amp = cv2.resize(amp_ov, (pw, ph), interpolation=cv2.INTER_LINEAR)
    p_dep = cv2.resize(dep_ov, (pw, ph), interpolation=cv2.INTER_LINEAR)
    for img, lbl in (
        (p_rgb, f"Model RGB ({rgb.shape[1]}x{rgb.shape[0]})"),
        (p_amp, f"RGB + Amp Overlay ({amp_scale})"),
        (p_dep, "RGB + Depth Overlay"),
    ):
        cv2.rectangle(img, (0, 0), (pw, 28), (0, 0, 0), -1)
        cv2.putText(img, lbl, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([p_rgb, p_amp, p_dep]), compact


def main():
    parser = argparse.ArgumentParser(description="Collect aligned 5-channel water/no_water dataset.")
    parser.add_argument("--user", default=getpass.getuser(), help="Collector name tag (prevents filename collisions)")
    parser.add_argument("--scene", default="default", help="Floor/lighting tag, e.g. tile_bright, wood_dim")
    parser.add_argument("--out", type=Path, default=DEFAULT_DATASET_DIR, help="Output dataset directory")
    parser.add_argument("--floor-lut", type=Path, default=DEFAULT_FLOOR_LUT, help="Path to calib/floor_lut.npz")
    parser.add_argument("--camera", type=int, default=None, help="Override /dev/video<N> (auto-detects USB cam if omitted)")
    parser.add_argument("--topic-prefix", default="", help="Auto-discovers /ilidar_lite_* if omitted")
    parser.add_argument("--interval", type=float, default=0.6, help="Seconds between frames in Auto-Capture mode")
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

    cap, cam_idx, cam_name = open_usb_camera(args.camera)
    print(f"[CAMERA] Opened /dev/video{cam_idx} ({cam_name})")

    rclpy.init()
    prefix = args.topic_prefix.strip()
    if not prefix:
        probe = Node("water_collector_probe")
        print("[ROS2] Searching for /ilidar_lite_* ...")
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

    print(f"[READY] Lite={prefix} | Output={out_dir} | User={user_tag} | Scene={scene_tag}")
    print(f"[LUT]   {aligner.out_w}x{aligner.out_h} (h={aligner.height_cm:.1f}cm, tilt={aligner.tilt_deg:.1f}deg)")
    print(f"[COUNT] Existing: no_water={counts['no_water']}, water={counts['water']}")
    print("Keys: [1]=no_water | [2]=water | [SPACE]=save | [a]=auto | [z]=undo | [c]=amp_scale | [q]=quit")

    win_name = "5ch Water Dataset Collector"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    label = "no_water"
    auto_mode = False
    amp_scale = "p1_99"
    last_auto_t = 0.0
    flash_until = 0.0
    seq = 1
    history: List[Tuple[str, Path, Path, Optional[Path]]] = []
    status_msg = "Ready. Press [1]=no_water, [2]=water, [SPACE]=capture, [a]=auto"

    def save_sample(rgb_raw: np.ndarray, snap: Dict[str, FrameSample], aligned: Dict[str, np.ndarray], compact: np.ndarray):
        nonlocal seq, flash_until, status_msg
        now_dt = datetime.now()
        ts = now_dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        sample_id = f"{ts}_{user_tag}_{scene_tag}_{seq:04d}"
        seq += 1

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
            "lite_stamp_ns": np.int64(snap["amplitude"].stamp_ns),
        }
        if "intensity" in aligned and "intensity" in snap:
            save_dict["intensity_aligned"] = aligned["intensity"]
            save_dict["intensity_raw"] = snap["intensity"].data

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
            "depth_valid_pct": f"{float((d_al > 0).mean() * 100.0):.1f}",
            "amp_median": f"{float(np.median(a_al)):.0f}",
            "lite_stamp_ns": str(snap["amplitude"].stamp_ns),
            "npz_relpath": str(npz_path.relative_to(out_dir)),
        }
        manifest_rows.append(row)
        rewrite_manifest(manifest_path, manifest_rows)

        counts[label] += 1
        history.append((label, npz_path, prev_path, raw_rgb_path))
        flash_until = time.monotonic() + 0.12
        status_msg = f"SAVED [{label.upper()}] {sample_id} (no_water={counts['no_water']}, water={counts['water']})"
        print(f"[SAVED] {label:8s} | total={counts['no_water']+counts['water']:4d} | {npz_path.name}")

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
            ok, rgb = cap.read()
            if not ok:
                print("USB RGB read failed.")
                break
            snap = node.synced_snapshot()
            now = time.monotonic()

            if snap is None:
                wait = cv2.resize(rgb, (800, 600), interpolation=cv2.INTER_AREA)
                cv2.putText(wait, "Waiting for HYBO Lite ROS 2 frames...", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imshow(win_name, wait)
                if (cv2.waitKey(10) & 0xFF) in (ord("q"), 27):
                    break
                continue

            depth = snap["depth"].data
            amp = snap["amplitude"].data
            inten = snap["intensity"].data if "intensity" in snap else None
            aligned = aligner.align(rgb, depth, amp, inten)
            panels, compact = make_preview_panels(aligned, amp_scale)

            # Auto-capture trigger (only when Lite frame is fresh < 0.5s old)
            lite_age_s = (time.monotonic_ns() - snap["amplitude"].received_ns) / 1e9
            if auto_mode and lite_age_s < 0.5 and (now - last_auto_t) >= args.interval:
                save_sample(rgb, snap, aligned, compact)
                last_auto_t = now

            # Top label banner (unmistakable color coding: blue/teal = no_water, red/orange = water)
            w = panels.shape[1]
            top_bar = np.zeros((54, w, 3), dtype=np.uint8)
            if label == "water":
                top_bar[:] = (20, 40, 190)  # bright red-orange in BGR
                lbl_txt = "LABEL: [2] WATER"
            else:
                top_bar[:] = (130, 95, 20)  # calm teal/blue in BGR
                lbl_txt = "LABEL: [1] NO_WATER"
            auto_txt = f"AUTO: ON ({args.interval:.1f}s)" if auto_mode else "AUTO: OFF"
            cnt_txt = f"no_water: {counts['no_water']}  |  water: {counts['water']}  |  total: {counts['no_water'] + counts['water']}"
            cv2.putText(top_bar, f"{lbl_txt}   |   {auto_txt}", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(top_bar, cnt_txt, (w - 430, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 255, 240), 2, cv2.LINE_AA)

            # Bottom controls bar
            bot_bar = np.full((52, w, 3), 26, dtype=np.uint8)
            cv2.putText(bot_bar, f"User:{user_tag}  Scene:{scene_tag}  |  {status_msg}", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 255, 190), 1, cv2.LINE_AA)
            cv2.putText(
                bot_bar,
                "Keys: [1]no_water  [2]water  [SPACE]Save 1  [a]Auto ON/OFF  [z]Undo  [c]AmpScale  [q]Quit",
                (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 215, 215), 1, cv2.LINE_AA,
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
                auto_mode = False  # safety: pause auto when switching label!
                status_msg = "Switched to NO_WATER (Auto paused for safety)"
            elif key == ord("2"):
                label = "water"
                auto_mode = False  # safety: pause auto when switching label!
                status_msg = "Switched to WATER (Auto paused for safety)"
            elif key == 32:  # SPACE
                save_sample(rgb, snap, aligned, compact)
            elif key == ord("a"):
                auto_mode = not auto_mode
                last_auto_t = 0.0
                status_msg = f"Auto-Capture {'STARTED' if auto_mode else 'STOPPED'} for [{label.upper()}]"
            elif key == ord("z"):
                undo_last()
            elif key == ord("c"):
                amp_scale = "log" if amp_scale == "p1_99" else "p1_99"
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
