#!/usr/bin/env python3
"""RGB-ToF water dataset collector with structured metadata, distance guidelines & live checklist.

Displays a clean 2x2 non-overlapping sensor grid + live 22/44-shot checklist side panel:
  [RGB (218x160) + 10/20/30cm lines] | [Amp (Grayscale) + 10/20/30cm lines] | [Checklist]
  [Amp 2D Gauss (Grayscale)]         | [Depth]                              | [22 / 44  ]

Saved data (.npz & raw_rgb .jpg) is ALWAYS 100% untouched RAW (no guidelines drawn),
aligned via calib/floor_lut.npz with nearest-timestamp RGB-Lite matching.

Keys:
  1 / 2 / 3 / 4 : Water amount = none(0mL) / small(10mL) / medium(30mL) / large(100mL+)
  l             : Toggle lighting = ON / OFF
  d             : Toggle distance = near(10-20cm) / mid(20-30cm)  [auto 'none' for empty floor]
  o             : Toggle object   = NO / YES
  n             : Jump to next incomplete checklist condition
  g             : Toggle 10/20/30cm ground-distance guidelines ON/OFF
  SPACE         : Capture 1 sample
  z             : Undo last captured sample
  q / ESC       : Quit
"""

import argparse
import csv
import getpass
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from preprocess import (
    CLASS_NAMES,
    DEFAULT_CALIB_PATH,
    DEFAULT_DATASET_DIR,
    DEFAULT_FLOOR_LUT,
    FloorLutAligner,
    colorize_depth,
    open_usb_camera,
)

# 6 standard floor types (key, short UI label, Korean description)
FLOOR_TYPES: List[Tuple[str, str, str]] = [
    ("bright_wood", "Bright Wood", "밝은 우드"),
    ("dark_wood", "Mid/Dark Wood", "중간·어두운 우드"),
    ("bright_stone", "Bright Stone", "밝은 스톤"),
    ("dark_stone", "Dark Stone", "어두운 스톤"),
    ("white_gloss", "White Gloss", "흰색 유광"),
    ("black_gloss", "Black Gloss", "검정 유광"),
]
FLOOR_TYPE_MAP = {k: (ui, kr) for k, ui, kr in FLOOR_TYPES}

WATER_AMOUNTS = ("none", "small", "medium", "large")
WATER_LABELS = {
    "none": "NONE (0mL)",
    "small": "SMALL (10mL)",
    "medium": "MED (30mL)",
    "large": "LARGE (100+)",
}
LIGHTING_VALUES = ("on", "off")
DISTANCE_VALUES = ("none", "near", "mid")

# Per-lighting checklist specification (22 shots per lighting; 44 shots for ON+OFF)
# Each entry: (water_amount, has_object, distance, target_count, short_label)
SLOTS_PER_LIGHTING: List[Tuple[str, bool, str, int, str]] = [
    ("none", False, "none", 6, "Empty Floor (3 ref + 3 eval)"),
    ("none", True, "near", 2, "Dry + Obj   [Near 10-20]"),
    ("none", True, "mid", 2, "Dry + Obj   [Mid  20-30]"),
    ("small", False, "near", 1, "S(10mL)  NoObj [Near]"),
    ("small", True, "near", 1, "S(10mL)  Obj   [Near]"),
    ("small", False, "mid", 1, "S(10mL)  NoObj [Mid ]"),
    ("small", True, "mid", 1, "S(10mL)  Obj   [Mid ]"),
    ("medium", False, "near", 1, "M(30mL)  NoObj [Near]"),
    ("medium", True, "near", 1, "M(30mL)  Obj   [Near]"),
    ("medium", False, "mid", 1, "M(30mL)  NoObj [Mid ]"),
    ("medium", True, "mid", 1, "M(30mL)  Obj   [Mid ]"),
    ("large", False, "near", 1, "L(100+)  NoObj [Near]"),
    ("large", True, "near", 1, "L(100+)  Obj   [Near]"),
    ("large", False, "mid", 1, "L(100+)  NoObj [Mid ]"),
    ("large", True, "mid", 1, "L(100+)  Obj   [Mid ]"),
]

ConditionKey = Tuple[str, str, bool, str]  # (lighting, water_amount, has_object, distance)


@dataclass
class FrameSample:
    received_ns: int
    stamp_ns: int
    data: np.ndarray


def sanitize_tag(text: str, fallback: str = "default") -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_").lower()
    return clean[:24] if clean else fallback


def compute_rgb_luma(rgb_bgr: np.ndarray) -> float:
    """Compute ITU-R BT.601 mean luminance (0..255) on BGR uint8 image."""
    b = rgb_bgr[:, :, 0].astype(np.float32)
    g = rgb_bgr[:, :, 1].astype(np.float32)
    r = rgb_bgr[:, :, 2].astype(np.float32)
    return float((0.299 * r + 0.587 * g + 0.114 * b).mean())


def compute_ground_distance_map(
    floor_lut_path: Path = DEFAULT_FLOOR_LUT,
    calib_path: Path = DEFAULT_CALIB_PATH,
) -> np.ndarray:
    """Return exact horizontal floor-plane distance (cm) from directly beneath ToF lens.

    Shape matches aligned crop (H, W) = (160, 218). Falls back to horizontal
    projection of floor_x_m if stereo calib_path is unavailable.
    """
    fl = np.load(floor_lut_path, allow_pickle=True)
    x0, y0, x1, y1 = [int(v) for v in fl["inscribed_crop"]]
    fx = fl["floor_x_m"][y0:y1, x0:x1].astype(np.float32)

    if Path(calib_path).exists():
        cb = np.load(calib_path, allow_pickle=True)
        if "ox_map" in cb and "oy_map" in cb and "plane_n" in fl and "plane_d" in fl:
            ox = cb["ox_map"][y0:y1, x0:x1].astype(np.float32)
            oy = cb["oy_map"][y0:y1, x0:x1].astype(np.float32)
            n = fl["plane_n"].astype(np.float32).ravel()
            n = n / max(float(np.linalg.norm(n)), 1e-8)
            d_m = float(fl["plane_d"])
            cam_fwd = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            u_fwd = cam_fwd - float(np.dot(cam_fwd, n)) * n
            u_fwd = u_fwd / max(float(np.linalg.norm(u_fwd)), 1e-8)
            p0 = -d_m * n
            pts = np.stack([fx, -fx * ox, -fx * oy], axis=-1)
            return np.tensordot((pts - p0) * np.float32(100.0), u_fwd, axes=([-1], [0])).astype(np.float32)

    tilt_rad = np.deg2rad(float(fl["tilt_deg"])) if "tilt_deg" in fl else np.deg2rad(36.0)
    return (fx * np.float32(100.0 * np.cos(tilt_rad))).astype(np.float32)


def compute_distance_polylines(
    fwd_cm: np.ndarray,
    distances_cm: Tuple[float, ...] = (10.0, 20.0, 30.0),
    out_w: int = 436,
    out_h: int = 320,
) -> Dict[float, np.ndarray]:
    """Extract smooth (N, 1, 2) int32 polylines for each horizontal ground distance."""
    h, w = fwd_cm.shape
    sx = out_w / float(w)
    sy = out_h / float(h)
    lines: Dict[float, np.ndarray] = {}
    for target in distances_cm:
        pts = []
        for col in range(0, w, 4):
            col_d = fwd_cm[:, col]
            # fwd_cm decreases from top (row 0) to bottom (row h-1)
            if col_d.min() <= target <= col_d.max():
                # Linear interpolation for sub-pixel smoothness
                idx = int(np.argmin(np.abs(col_d - target)))
                row_f = float(idx)
                if 0 < idx < h - 1:
                    d0, d1 = float(col_d[idx - 1]), float(col_d[idx])
                    d2 = float(col_d[idx + 1])
                    if (d0 - target) * (d1 - target) <= 0 and abs(d0 - d1) > 1e-4:
                        row_f = (idx - 1) + (d0 - target) / (d0 - d1)
                    elif (d1 - target) * (d2 - target) <= 0 and abs(d1 - d2) > 1e-4:
                        row_f = idx + (d1 - target) / (d1 - d2)
                pts.append([int(round(col * sx)), int(round(row_f * sy))])
        if len(pts) >= 2:
            lines[target] = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    return lines


def draw_distance_guidelines(
    panel: np.ndarray,
    polylines: Dict[float, np.ndarray],
    active_distance: str = "none",
) -> None:
    """Draw 10 / 20 / 30 cm calibrated floor-distance lines onto a live preview panel."""
    styles = {
        10.0: ((0, 230, 120), "10cm"),
        20.0: ((0, 220, 255), "20cm"),
        30.0: ((40, 120, 255), "30cm"),
    }
    w = panel.shape[1]
    for dist, pts in polylines.items():
        color, tag = styles.get(dist, ((200, 200, 200), f"{dist:.0f}cm"))
        # Highlight boundary of currently selected distance band
        thick = 2 if (
            (active_distance == "near" and dist in (10.0, 20.0))
            or (active_distance == "mid" and dist in (20.0, 30.0))
        ) else 1
        # Dashed polyline for clean visibility
        for i in range(0, len(pts) - 1, 2):
            p1 = tuple(int(v) for v in pts[i, 0])
            p2 = tuple(int(v) for v in pts[i + 1, 0])
            cv2.line(panel, p1, p2, color, thick, cv2.LINE_AA)
        # Right-side label badge
        ry = int(pts[-1, 0, 1])
        lx = max(6, w - 50)
        ly = max(36, min(panel.shape[0] - 6, ry - 4))
        cv2.putText(panel, tag, (lx + 1, ly + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(panel, tag, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    # Subtle zone tags ("NEAR" / "MID") on left side
    if 10.0 in polylines and 20.0 in polylines:
        ym = int((polylines[10.0][0, 0, 1] + polylines[20.0][0, 0, 1]) * 0.5)
        c = (0, 255, 160) if active_distance == "near" else (180, 180, 180)
        cv2.putText(panel, "NEAR (10-20)", (8, ym), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(panel, "NEAR (10-20)", (7, ym - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)
    if 20.0 in polylines and 30.0 in polylines:
        ym = int((polylines[20.0][0, 0, 1] + polylines[30.0][0, 0, 1]) * 0.5)
        c = (0, 220, 255) if active_distance == "mid" else (180, 180, 180)
        cv2.putText(panel, "MID (20-30)", (8, ym), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(panel, "MID (20-30)", (7, ym - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)


def decode_ros_image_u16(msg, slot: str) -> FrameSample:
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


def decode_ros_confidence(msg) -> FrameSample:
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


def build_ros_classes():
    """Import ROS 2 lazily so pure helpers (guidelines, checklist, manifest) can be tested anywhere."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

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
                    if target_ns is None:
                        best_stamp = max(common)
                    else:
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
                return {k: self._bufs[k][-1] for k in req}

    return rclpy, Node, discover_lite_prefix, LiteCollectorSub


MANIFEST_FIELDS = [
    "sample_id",
    "label",
    "user",
    "place_id",
    "scene",
    "floor_type",
    "lighting",
    "water_amount",
    "distance",
    "has_object",
    "timestamp",
    "rgb_luma_mean",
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


def parse_bool_str(val: str) -> bool:
    return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


def build_place_slot_counts(manifest_rows: List[Dict[str, str]], place_id: str) -> Dict[ConditionKey, int]:
    """Count completed shots per condition for the active place_id from manifest.csv."""
    slot_counts: Dict[ConditionKey, int] = {}
    for r in manifest_rows:
        r_place = r.get("place_id") or r.get("scene") or ""
        if r_place != place_id:
            continue
        lt = (r.get("lighting") or "").strip().lower()
        wa = (r.get("water_amount") or "").strip().lower()
        di = (r.get("distance") or "").strip().lower()
        ob = parse_bool_str(r.get("has_object", "false"))
        if lt in LIGHTING_VALUES and wa in WATER_AMOUNTS and di in DISTANCE_VALUES:
            key: ConditionKey = (lt, wa, ob, di)
            slot_counts[key] = slot_counts.get(key, 0) + 1
    return slot_counts


def active_lighting_modes(lighting_mode: str) -> Tuple[str, ...]:
    if lighting_mode == "on":
        return ("on",)
    if lighting_mode == "off":
        return ("off",)
    return ("on", "off")


def find_next_incomplete_condition(
    slot_counts: Dict[ConditionKey, int],
    lighting_mode: str,
    current: ConditionKey,
) -> Optional[ConditionKey]:
    """Return the next incomplete slot in physical shooting order (avoids re-drying floor).

    Order: Empty (ON->OFF) -> Dry+Obj (ON->OFF) -> Small 10mL (ON->OFF)
           -> Med 30mL (ON->OFF) -> Large 100mL+ (ON->OFF).
    """
    lt_list = active_lighting_modes(lighting_mode)
    stage_groups = [
        [("none", False, "none", 6)],
        [("none", True, "near", 2), ("none", True, "mid", 2)],
        [("small", False, "near", 1), ("small", True, "near", 1), ("small", False, "mid", 1), ("small", True, "mid", 1)],
        [("medium", False, "near", 1), ("medium", True, "near", 1), ("medium", False, "mid", 1), ("medium", True, "mid", 1)],
        [("large", False, "near", 1), ("large", True, "near", 1), ("large", False, "mid", 1), ("large", True, "mid", 1)],
    ]
    ordered: List[Tuple[ConditionKey, int]] = []
    for group in stage_groups:
        for lt in lt_list:
            for wa, ob, di, tgt in group:
                ordered.append(((lt, wa, ob, di), tgt))

    start_idx = 0
    for i, (k, _) in enumerate(ordered):
        if k == current:
            start_idx = (i + 1) % len(ordered)
            break

    for offset in range(len(ordered)):
        k, tgt = ordered[(start_idx + offset) % len(ordered)]
        if slot_counts.get(k, 0) < tgt:
            return k
    return None


def render_checklist_panel(
    panel_h: int,
    place_id: str,
    floor_type: str,
    lighting_mode: str,
    current: ConditionKey,
    slot_counts: Dict[ConditionKey, int],
    rgb_luma: float,
    show_guides: bool,
    panel_w: int = 360,
) -> np.ndarray:
    """Render live 22/44-shot progress & condition checklist side panel."""
    panel = np.full((panel_h, panel_w, 3), 22, dtype=np.uint8)
    lt_list = active_lighting_modes(lighting_mode)
    total_target = 22 * len(lt_list)
    total_done_capped = 0
    total_saved = 0
    for lt in lt_list:
        for wa, ob, di, tgt, _ in SLOTS_PER_LIGHTING:
            c = slot_counts.get((lt, wa, ob, di), 0)
            total_done_capped += min(c, tgt)
            total_saved += c

    # Header block
    cv2.rectangle(panel, (0, 0), (panel_w, 64), (36, 36, 44), -1)
    ft_ui = FLOOR_TYPE_MAP.get(floor_type, (floor_type, floor_type))[0]
    cv2.putText(panel, f"PLACE: {place_id} ({ft_ui})", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"PROGRESS: {total_done_capped}/{total_target}  (saved {total_saved})  Luma:{rgb_luma:4.0f}",
        (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 255, 190), 1, cv2.LINE_AA,
    )
    # Progress bar
    bar_x0, bar_x1, bar_y0, bar_y1 = 10, panel_w - 10, 52, 60
    cv2.rectangle(panel, (bar_x0, bar_y0), (bar_x1, bar_y1), (60, 60, 70), -1)
    frac = min(1.0, total_done_capped / max(total_target, 1))
    fill_x = bar_x0 + int(round((bar_x1 - bar_x0) * frac))
    bar_col = (60, 220, 110) if total_done_capped >= total_target else (0, 190, 255)
    cv2.rectangle(panel, (bar_x0, bar_y0), (fill_x, bar_y1), bar_col, -1)

    cur_lt, cur_wa, cur_ob, cur_di = current
    y = 80
    # Current active condition card
    card_col = (28, 45, 130) if cur_wa != "none" else (95, 72, 22)
    cv2.rectangle(panel, (8, y - 12), (panel_w - 8, y + 54), card_col, -1)
    cv2.rectangle(panel, (8, y - 12), (panel_w - 8, y + 54), (220, 220, 220), 1)
    cv2.putText(
        panel,
        f"ACTIVE:  WATER={WATER_LABELS[cur_wa]}",
        (16, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"LIGHT={cur_lt.upper()}  |  DIST={cur_di.upper()}  |  OBJ={'YES' if cur_ob else 'NO'}",
        (16, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 255, 200), 1, cv2.LINE_AA,
    )
    cur_cnt = slot_counts.get(current, 0)
    cur_tgt = next((t for wa, ob, di, t, _ in SLOTS_PER_LIGHTING if (wa, ob, di) == (cur_wa, cur_ob, cur_di)), 0)
    slot_stat = f"Slot: {cur_cnt}/{cur_tgt}  |  Guides: {'ON' if show_guides else 'OFF'}"
    cv2.putText(panel, slot_stat, (16, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 230, 255), 1, cv2.LINE_AA)

    y = 152
    # Compact lighting matrix for each active lighting mode
    for lt in lt_list:
        lt_done = sum(min(slot_counts.get((lt, wa, ob, di), 0), t) for wa, ob, di, t, _ in SLOTS_PER_LIGHTING)
        hdr_bg = (52, 68, 84) if lt == cur_lt else (34, 34, 42)
        cv2.rectangle(panel, (8, y - 13), (panel_w - 8, y + 6), hdr_bg, -1)
        lt_col = (100, 255, 160) if lt_done >= 22 else (255, 230, 120)
        cv2.putText(
            panel,
            f"LIGHT: {lt.upper()}  ({lt_done}/22)",
            (14, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, lt_col, 1, cv2.LINE_AA,
        )
        for col_lbl, cx in zip(("NX", "NO", "MX", "MO"), (168, 216, 264, 312)):
            cv2.putText(panel, col_lbl, (cx, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (185, 225, 255), 1, cv2.LINE_AA)
        y += 22

        # Row 1: Empty floor (target 6)
        k_emp: ConditionKey = (lt, "none", False, "none")
        c_emp = slot_counts.get(k_emp, 0)
        is_sel = (k_emp == current)
        if is_sel:
            cv2.rectangle(panel, (8, y - 13), (panel_w - 8, y + 5), (0, 150, 210), -1)
        col = (255, 255, 255) if is_sel else ((90, 240, 130) if c_emp >= 6 else (200, 200, 200))
        mark = "OK" if c_emp >= 6 else "  "
        cv2.putText(panel, f"Empty Floor (pre-water)   {c_emp}/6  {mark}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, col, 1, cv2.LINE_AA)
        y += 21

        # Row 2: Dry + Obj (Near 2, Mid 2)
        cv2.putText(panel, "Dry + Obj", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (200, 200, 200), 1, cv2.LINE_AA)
        dry_cells = [
            ((lt, "none", True, "near"), 2, 166, "N:"),
            ((lt, "none", True, "mid"), 2, 260, "M:"),
        ]
        for k_c, tgt, cx, pref in dry_cells:
            cc = slot_counts.get(k_c, 0)
            sel = (k_c == current)
            if sel:
                cv2.rectangle(panel, (cx - 4, y - 13), (cx + 76, y + 5), (0, 150, 210), -1)
            c_txt = (255, 255, 255) if sel else ((90, 240, 130) if cc >= tgt else (180, 180, 180))
            cv2.putText(panel, f"{pref}{cc}/{tgt}", (cx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, c_txt, 1, cv2.LINE_AA)
        y += 22

        # Rows 3-5: Small / Med / Large x (Near NoObj, Near Obj, Mid NoObj, Mid Obj)
        col_xs = (166, 214, 262, 310)
        for wa, wa_txt in (("small", "Small 10mL"), ("medium", "Med   30mL"), ("large", "Large 100+")):
            cv2.putText(panel, wa_txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (215, 225, 235), 1, cv2.LINE_AA)
            combos = [
                (False, "near"),
                (True, "near"),
                (False, "mid"),
                (True, "mid"),
            ]
            for (ob, di), cx in zip(combos, col_xs):
                k_c: ConditionKey = (lt, wa, ob, di)
                cc = slot_counts.get(k_c, 0)
                sel = (k_c == current)
                if sel:
                    cv2.rectangle(panel, (cx - 4, y - 13), (cx + 38, y + 5), (0, 150, 210), -1)
                c_txt = (255, 255, 255) if sel else ((90, 240, 130) if cc >= 1 else (165, 165, 165))
                cv2.putText(panel, f"{cc}/1", (cx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, c_txt, 1, cv2.LINE_AA)
            y += 21

        y += 14

    # Compact legend at bottom of checklist panel
    ly = panel_h - 68
    cv2.line(panel, (10, ly - 10), (panel_w - 10, ly - 10), (65, 65, 75), 1)
    cv2.putText(panel, "NX=Near+NoObj  NO=Near+Obj", (12, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (165, 175, 185), 1, cv2.LINE_AA)
    cv2.putText(panel, "MX=Mid+NoObj   MO=Mid+Obj", (12, ly + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (165, 175, 185), 1, cv2.LINE_AA)
    cv2.putText(panel, "[n] Jump next unfinished  [g] Guides", (12, ly + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "[SPACE] Save   [z] Undo   [q] Quit", (12, ly + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
    return panel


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
    aligned: Dict[str, np.ndarray],
    amp_raw: np.ndarray,
    crop: Tuple[int, int, int, int],
    polylines: Optional[Dict[float, np.ndarray]] = None,
    show_guides: bool = True,
    active_distance: str = "none",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (2x2 live display 872x640, compact clean 2x2 preview 436x320)."""
    rgb = aligned["rgb"]
    amp_raw_g = render_amp_gray(aligned["amplitude"])
    amp_gauss_g = render_amp_gauss_gray_full(amp_raw, crop)
    dep_v = colorize_depth(aligned["depth"])

    # Clean compact preview saved to disk (NO guidelines)
    compact = np.vstack([np.hstack([rgb, amp_raw_g]), np.hstack([amp_gauss_g, dep_v])])

    pw, ph = 436, 320
    items = [
        (rgb, f"RGB ({rgb.shape[1]}x{rgb.shape[0]})", True),
        (amp_raw_g, "Amp (Grayscale)", False),
        (amp_gauss_g, "Amp 2D Gauss (Grayscale)", True),
        (dep_v, "Depth", False),
    ]
    tiles = []
    for img, lbl, want_guide in items:
        up = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_LINEAR)
        if show_guides and want_guide and polylines:
            draw_distance_guidelines(up, polylines, active_distance=active_distance)
        hdr = np.full((24, pw, 3), 12, dtype=np.uint8)
        cv2.putText(hdr, lbl, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([hdr, up]))
    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    return grid, compact


def prompt_session_metadata(
    user_arg: Optional[str],
    place_arg: Optional[str],
    floor_type_arg: Optional[str],
    lighting_mode_arg: Optional[str],
) -> Tuple[str, str, str, str]:
    """Resolve session-level metadata (CLI args first, interactive prompt only if omitted)."""
    interactive = sys.stdin.isatty()

    if user_arg:
        user_tag = sanitize_tag(user_arg, fallback="user")
    elif interactive:
        default_u = sanitize_tag(getpass.getuser(), fallback="user")
        raw = input(f"촬영자 (user) [{default_u}]: ").strip()
        user_tag = sanitize_tag(raw or default_u, fallback="user")
    else:
        user_tag = sanitize_tag(getpass.getuser(), fallback="user")

    if place_arg:
        place_id = sanitize_tag(place_arg, fallback="floor_01")
    elif interactive:
        raw = input("장소 ID (place_id, 예: floor_01) [floor_01]: ").strip()
        place_id = sanitize_tag(raw or "floor_01", fallback="floor_01")
    else:
        place_id = "floor_01"

    valid_keys = [k for k, _, _ in FLOOR_TYPES]
    if floor_type_arg:
        ft = sanitize_tag(floor_type_arg, fallback="bright_wood")
        floor_type = ft if ft in valid_keys else ft
    elif interactive:
        print("\n바닥 유형 선택:")
        for i, (k, ui, kr) in enumerate(FLOOR_TYPES, start=1):
            print(f"  [{i}] {k:14s} - {kr} ({ui})")
        raw = input("번호 또는 이름 입력 [1]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(FLOOR_TYPES):
            floor_type = FLOOR_TYPES[int(raw) - 1][0]
        elif raw:
            floor_type = sanitize_tag(raw, fallback="bright_wood")
        else:
            floor_type = FLOOR_TYPES[0][0]
    else:
        floor_type = "bright_wood"

    if lighting_mode_arg:
        lighting_mode = lighting_mode_arg
    elif interactive:
        print("\n조명 제어 가능 여부:")
        print("  [1] both (ON/OFF 둘 다 가능 -> 총 44장)")
        print("  [2] on   (조명 ON 고정      -> 총 22장)")
        print("  [3] off  (조명 OFF 고정     -> 총 22장)")
        raw = input("선택 [1]: ").strip().lower()
        lighting_mode = {"1": "both", "both": "both", "2": "on", "on": "on", "3": "off", "off": "off"}.get(raw, "both")
    else:
        lighting_mode = "both"

    return user_tag, place_id, floor_type, lighting_mode


def main():
    parser = argparse.ArgumentParser(description="Collect structured RGB-ToF water segmentation dataset.")
    parser.add_argument("--user", default=None, help="Collector ID (e.g. js)")
    parser.add_argument("--place", "--scene", dest="place", default=None, help="Place/surface ID (e.g. floor_01)")
    parser.add_argument(
        "--floor-type",
        default=None,
        help=f"Floor category: {', '.join(k for k, _, _ in FLOOR_TYPES)}",
    )
    parser.add_argument(
        "--lighting-mode",
        choices=("both", "on", "off"),
        default=None,
        help="Checklist target: 'both' (44 shots, ON+OFF), 'on' (22 shots), or 'off' (22 shots)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_DATASET_DIR, help="Output dataset directory (e.g. dataset_v2)")
    parser.add_argument("--floor-lut", type=Path, default=DEFAULT_FLOOR_LUT, help="Path to calib/floor_lut.npz")
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB_PATH, help="Path to stereo calib .npz (for exact 10/20/30cm lines)")
    parser.add_argument("--camera", type=int, default=None, help="Override /dev/video<N> (auto-detects USB cam if omitted)")
    parser.add_argument("--camera-url", default=None, help="Windows camera bridge URL for WSL2 (e.g. http://127.0.0.1:5000/video or 'auto')")
    parser.add_argument("--topic-prefix", default="", help="Auto-discovers /ilidar_lite_* if omitted")
    parser.add_argument("--no-raw-rgb", action="store_true", help="Skip saving full-res 1280x960 raw RGB JPG (default: saved)")
    args = parser.parse_args()
    save_raw_rgb = not args.no_raw_rgb

    user_tag, place_id, floor_type, lighting_mode = prompt_session_metadata(
        args.user, args.place, args.floor_type, args.lighting_mode
    )
    aligner = FloorLutAligner(args.floor_lut)
    fwd_cm = compute_ground_distance_map(args.floor_lut, args.calib)
    dist_polylines = compute_distance_polylines(fwd_cm, (10.0, 20.0, 30.0), out_w=436, out_h=320)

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
    slot_counts = build_place_slot_counts(manifest_rows, place_id)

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
            f"Frames will be resized to {aligner.rgb_w}x{aligner.rgb_h} for LUT alignment."
        )

    rclpy, Node, discover_lite_prefix, LiteCollectorSub = build_ros_classes()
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

    # Initial capture condition: start on first incomplete slot (typically Empty Floor pre-water!)
    default_lt = "off" if lighting_mode == "off" else "on"
    init_cond: ConditionKey = (default_lt, "none", False, "none")
    nxt = find_next_incomplete_condition(slot_counts, lighting_mode, (default_lt, "large", True, "mid"))
    if nxt is not None:
        init_cond = nxt
    lighting, water_amount, has_object, distance = init_cond

    print(f"[READY]  Lite={prefix} | Out={out_dir}")
    print(f"[META]   user={user_tag} | place={place_id} | floor_type={floor_type} | lighting_mode={lighting_mode}")
    print(f"[LUT]    {aligner.out_w}x{aligner.out_h} (h={aligner.height_cm:.1f}cm, tilt={aligner.tilt_deg:.1f}deg)")
    print(f"[COUNT]  Dataset total: no_water={counts['no_water']}, water={counts['water']}")
    print("Keys: [1]=none [2]=small [3]=med [4]=large | [l]=light [d]=dist [o]=obj | [n]=next [g]=guides | [SPACE]=save [z]=undo [q]=quit")

    win_name = "Water Dataset Collector"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    flash_until = 0.0
    # Continue sequence numbering cleanly from existing files for this place
    seq = sum(1 for r in manifest_rows if (r.get("place_id") or r.get("scene")) == place_id) + 1
    show_guides = True
    # Undo stack stores: (label, cond_key, npz_path, prev_path, raw_rgb_path)
    history: List[Tuple[str, ConditionKey, Path, Path, Optional[Path]]] = []
    status_msg = "Ready. [1-4]=water  [l]=light  [d]=dist  [o]=obj  [n]=next  [SPACE]=save"

    def normalize_condition():
        nonlocal distance
        if water_amount == "none" and not has_object:
            distance = "none"
        elif distance == "none":
            distance = "near"

    def save_sample(
        rgb_raw: np.ndarray,
        rgb_ns: int,
        snap: Dict[str, FrameSample],
        aligned: Dict[str, np.ndarray],
        compact: np.ndarray,
        luma_val: float,
    ):
        nonlocal seq, flash_until, status_msg
        normalize_condition()
        label = "no_water" if water_amount == "none" else "water"
        cond_key: ConditionKey = (lighting, water_amount, has_object, distance)

        now_dt = datetime.now()
        ts_str = now_dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        sample_id = f"{ts_str}_{user_tag}_{place_id}_{seq:04d}"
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
            "place_id": place_id,
            "scene": place_id,
            "floor_type": floor_type,
            "lighting": lighting,
            "water_amount": water_amount,
            "distance": distance,
            "has_object": np.bool_(has_object),
            "rgb_luma_mean": np.float32(luma_val),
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
            "place_id": place_id,
            "scene": place_id,
            "floor_type": floor_type,
            "lighting": lighting,
            "water_amount": water_amount,
            "distance": distance,
            "has_object": "true" if has_object else "false",
            "timestamp": now_dt.isoformat(timespec="milliseconds"),
            "rgb_luma_mean": f"{luma_val:.1f}",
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
        slot_counts[cond_key] = slot_counts.get(cond_key, 0) + 1
        history.append((label, cond_key, npz_path, prev_path, raw_rgb_path))
        flash_until = time.monotonic() + 0.12

        tgt = next((t for wa, ob, di, t, _ in SLOTS_PER_LIGHTING if (wa, ob, di) == (water_amount, has_object, distance)), 0)
        done_now = slot_counts[cond_key]
        status_msg = (
            f"SAVED [{water_amount.upper()}|{lighting.upper()}|{distance.upper()}|obj={'Y' if has_object else 'N'}] "
            f"({done_now}/{tgt}) luma={luma_val:.0f} dt={dt_ms:+.0f}ms"
        )
        print(f"[SAVED] {sample_id} | {status_msg}")

    def undo_last():
        nonlocal status_msg
        if not history:
            status_msg = "Nothing to undo in this session."
            return
        lbl, cond_key, npz_p, prev_p, raw_p = history.pop()
        for p in (npz_p, prev_p, raw_p):
            if p is not None and p.exists():
                p.unlink()
        if manifest_rows:
            manifest_rows.pop()
            rewrite_manifest(manifest_path, manifest_rows)
        counts[lbl] = max(0, counts[lbl] - 1)
        slot_counts[cond_key] = max(0, slot_counts.get(cond_key, 1) - 1)
        status_msg = f"UNDONE {npz_p.name} (no_water={counts['no_water']}, water={counts['water']})"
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
            luma_live = compute_rgb_luma(aligned["rgb"])

            normalize_condition()
            cur_key: ConditionKey = (lighting, water_amount, has_object, distance)
            panels, compact = make_preview_panels(
                aligned, amp, aligner.crop,
                polylines=dist_polylines,
                show_guides=show_guides,
                active_distance=distance,
            )
            side = render_checklist_panel(
                panel_h=panels.shape[0],
                place_id=place_id,
                floor_type=floor_type,
                lighting_mode=lighting_mode,
                current=cur_key,
                slot_counts=slot_counts,
                rgb_luma=luma_live,
                show_guides=show_guides,
            )
            body = np.hstack([panels, side])
            w = body.shape[1]

            top_bar = np.zeros((52, w, 3), dtype=np.uint8)
            if water_amount != "none":
                top_bar[:] = (20, 40, 185)
                lbl_txt = f"WATER: {WATER_LABELS[water_amount]}"
            else:
                top_bar[:] = (120, 88, 20)
                lbl_txt = "NO_WATER (DRY)"
            dt_live_ms = (snap["amplitude"].received_ns - rgb_ns) / 1e6
            cond_txt = f"LIGHT:{lighting.upper()} | DIST:{distance.upper()} | OBJ:{'YES' if has_object else 'NO'} | dt:{dt_live_ms:+.0f}ms"
            cv2.putText(top_bar, lbl_txt, (14, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(top_bar, cond_txt, (360, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 255, 220), 2, cv2.LINE_AA)

            bot_bar = np.full((52, w, 3), 24, dtype=np.uint8)
            cv2.putText(bot_bar, f"User:{user_tag}  Place:{place_id} ({floor_type})  |  {status_msg}", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 255, 190), 1, cv2.LINE_AA)
            cv2.putText(
                bot_bar,
                "Keys: [1]None [2]Small [3]Med [4]Large | [l]Light [d]Dist [o]Obj | [n]Next [g]Guides | [SPACE]Save [z]Undo [q]Quit",
                (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA,
            )

            frame_vis = np.vstack([top_bar, body, bot_bar])
            if now < flash_until:
                cv2.rectangle(frame_vis, (2, 2), (frame_vis.shape[1] - 3, frame_vis.shape[0] - 3), (255, 255, 255), 6)

            cv2.imshow(win_name, frame_vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("1"):
                water_amount = "none"
                if not has_object:
                    distance = "none"
                status_msg = "Water = NONE (0mL)"
            elif key == ord("2"):
                water_amount = "small"
                if distance == "none":
                    distance = "near"
                status_msg = "Water = SMALL (10mL)"
            elif key == ord("3"):
                water_amount = "medium"
                if distance == "none":
                    distance = "near"
                status_msg = "Water = MEDIUM (30mL)"
            elif key == ord("4"):
                water_amount = "large"
                if distance == "none":
                    distance = "near"
                status_msg = "Water = LARGE (100mL+)"
            elif key == ord("l"):
                lighting = "off" if lighting == "on" else "on"
                status_msg = f"Lighting = {lighting.upper()}"
            elif key == ord("o"):
                has_object = not has_object
                normalize_condition()
                status_msg = f"Object = {'YES' if has_object else 'NO'} (dist={distance.upper()})"
            elif key == ord("d"):
                if water_amount == "none" and not has_object:
                    distance = "none"
                    status_msg = "Empty floor has no distance (press [o] for Dry+Obj or [2-4] for Water)"
                else:
                    distance = "mid" if distance == "near" else "near"
                    status_msg = f"Distance = {distance.upper()} ({'10-20cm' if distance == 'near' else '20-30cm'})"
            elif key == ord("g"):
                show_guides = not show_guides
                status_msg = f"10/20/30cm Guidelines = {'ON' if show_guides else 'OFF'}"
            elif key == ord("n"):
                nxt_slot = find_next_incomplete_condition(slot_counts, lighting_mode, cur_key)
                if nxt_slot is None:
                    status_msg = f"ALL SLOTS COMPLETE for {place_id}! Press [q] to finish or keep shooting extras."
                else:
                    lighting, water_amount, has_object, distance = nxt_slot
                    status_msg = f"Jumped to next slot: {water_amount.upper()} | {lighting.upper()} | {distance.upper()} | obj={'Y' if has_object else 'N'}"
            elif key == 32:  # SPACE
                save_sample(rgb_raw, rgb_ns, snap, aligned, compact, luma_live)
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
