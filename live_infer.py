#!/usr/bin/env python3
"""Real-time floor water detection demo using trained 3ch/5ch/6ch MobileNetV2 ONNX.

Runs directly in system Python + ROS 2 (NO PyTorch required!).
Uses onnxruntime if installed, and automatically falls back to OpenCV cv2.dnn.

Keys:
  s       : Toggle probability EMA smoothing (ON / OFF)
  c       : Toggle Amplitude preview scaling (p1_99 / log)
  SPACE   : Save live inference screenshot
  q / ESC : Quit
"""

import argparse
import json
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from preprocess import (
    AMP_MODES,
    CLASS_NAMES,
    DEFAULT_FLOOR_LUT,
    DEPTH_MODES,
    REPO_DIR,
    FloorLutAligner,
    build_model_input,
    colorize_amp,
    colorize_depth,
    open_usb_camera,
)


class OnnxClassifier:
    """Unified ONNX inference wrapper supporting onnxruntime OR OpenCV cv2.dnn."""

    def __init__(self, onnx_path: Path):
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        self.onnx_path = onnx_path
        self.backend = ""
        self._ort = None
        self._ort_input = ""
        self._dnn = None

        try:
            import onnxruntime as ort

            self._ort = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self._ort_input = self._ort.get_inputs()[0].name
            self.backend = "onnxruntime"
        except Exception:
            self._dnn = cv2.dnn.readNetFromONNX(str(onnx_path))
            self._dnn.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._dnn.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.backend = "cv2.dnn"

    def predict_proba(self, x_chw: np.ndarray) -> np.ndarray:
        """Return softmax probabilities [p_no_water, p_water] for float32 (C, H, W) input."""
        blob = np.ascontiguousarray(x_chw[None, ...], dtype=np.float32)
        if self._ort is not None:
            logits = self._ort.run(None, {self._ort_input: blob})[0][0]
        else:
            self._dnn.setInput(blob)
            logits = self._dnn.forward()[0]
        logits = logits.astype(np.float64)
        logits -= logits.max()
        exp = np.exp(logits)
        return (exp / exp.sum()).astype(np.float32)


def resolve_model_config(
    onnx_path: Path,
    cli_channels: Optional[int],
    cli_amp_mode: Optional[str],
    cli_depth_mode: Optional[str],
) -> Tuple[int, str, str]:
    meta = {}
    meta_path = onnx_path.parent / "train_summary.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    if cli_channels is not None:
        channels = cli_channels
    elif "channels" in meta:
        channels = int(meta["channels"])
    else:
        m = re.search(r"(\d+)ch", onnx_path.name)
        channels = int(m.group(1)) if (m and int(m.group(1)) in (3, 4, 5, 6)) else 5

    amp_mode = cli_amp_mode or str(meta.get("amp_mode", "log"))
    depth_mode = cli_depth_mode or str(meta.get("depth_mode", "raw"))
    return channels, amp_mode, depth_mode


def run_offline_npz(onnx_path: Path, npz_path: Path, channels: int, amp_mode: str, depth_mode: str, lut_path: Path):
    clf = OnnxClassifier(onnx_path)
    d = np.load(npz_path, allow_pickle=True)
    rgb = d["rgb_aligned"]
    depth = d["depth_aligned"]
    amp = d["amplitude_aligned"]
    inten = d["intensity_aligned"] if "intensity_aligned" in d else None
    x = build_model_input(
        rgb, depth, amp, inten,
        channels=channels, amp_mode=amp_mode, depth_mode=depth_mode, lut_path=lut_path,
    )

    _ = clf.predict_proba(x)
    t0 = time.perf_counter()
    for _ in range(10):
        probs = clf.predict_proba(x)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    pred_idx = int(np.argmax(probs))
    true_lbl = str(d["label"]) if "label" in d else "unknown"
    print(
        f"[OFFLINE INFER] backend={clf.backend} | ch={channels} (amp={amp_mode}, depth={depth_mode}) | "
        f"input={x.shape} | latency={dt_ms:.1f} ms | true={true_lbl} | pred={CLASS_NAMES[pred_idx]} "
        f"(no_water={probs[0]*100:.1f}%, water={probs[1]*100:.1f}%)"
    )


def run_live(args, channels: int, amp_mode: str, depth_mode: str):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    @dataclass
    class FrameSample:
        received_ns: int
        stamp_ns: int
        data: np.ndarray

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
            raise ValueError(f"Unsupported encoding: {msg.encoding!r}")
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

    class LiteInferSub(Node):
        def __init__(self, prefix: str):
            super().__init__("water_live_infer")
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

    clf = OnnxClassifier(args.model)
    aligner = FloorLutAligner(args.floor_lut)
    cap, cam_idx, cam_name = open_usb_camera(args.camera)
    print(f"[MODEL]  {args.model} ({channels}ch, amp={amp_mode}, depth={depth_mode}, backend={clf.backend})")
    print(f"[CAMERA] /dev/video{cam_idx} ({cam_name})")

    rclpy.init()
    prefix = args.topic_prefix.strip()
    if not prefix:
        probe = Node("water_infer_probe")
        print("[ROS2]   Searching for /ilidar_lite_* ...")
        prefix = discover_lite_prefix(probe, timeout_s=6.0)
        probe.destroy_node()
        if not prefix:
            cap.release()
            rclpy.shutdown()
            raise SystemExit("No /ilidar_lite_* topic found. Launch ilidar_lite_ros2 lite.launch.py first.")

    node = LiteInferSub(prefix)
    ros_thread = Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    win_name = "Live 5ch Floor Water Detection"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    smooth_on = True
    ema_water = 0.0
    amp_scale = "p1_99"
    fps = 0.0
    last_t = time.perf_counter()
    shot_dir = REPO_DIR / "runs" / "live_shots"

    try:
        while True:
            ok, rgb = cap.read()
            if not ok:
                break
            snap = node.synced_snapshot()
            now = time.perf_counter()
            fps = 0.85 * fps + 0.15 / max(now - last_t, 1e-4) if fps > 0 else 1.0 / max(now - last_t, 1e-4)
            last_t = now

            if snap is None:
                wait = cv2.resize(rgb, (800, 600), interpolation=cv2.INTER_AREA)
                cv2.putText(wait, "Waiting for HYBO Lite frames...", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imshow(win_name, wait)
                if (cv2.waitKey(10) & 0xFF) in (ord("q"), 27):
                    break
                continue

            depth = snap["depth"].data
            amp = snap["amplitude"].data
            inten = snap["intensity"].data if "intensity" in snap else None

            t0 = time.perf_counter()
            aligned = aligner.align(rgb, depth, amp, inten)
            x_chw = build_model_input(
                aligned["rgb"], aligned["depth"], aligned["amplitude"],
                aligned.get("intensity"),
                channels=channels, amp_mode=amp_mode, depth_mode=depth_mode, lut_path=args.floor_lut,
            )
            probs = clf.predict_proba(x_chw)
            infer_ms = (time.perf_counter() - t0) * 1000.0

            p_water_raw = float(probs[1])
            ema_water = 0.60 * ema_water + 0.40 * p_water_raw if smooth_on else p_water_raw
            p_water = ema_water
            is_water = p_water >= args.threshold

            # Render 3-panel view
            rgb_m = aligned["rgb"]
            amp_ov = cv2.addWeighted(rgb_m, 0.50, colorize_amp(aligned["amplitude"], amp_scale), 0.50, 0)
            dep_ov = cv2.addWeighted(rgb_m, 0.55, colorize_depth(aligned["depth"]), 0.45, 0)
            pw, ph = 420, 308
            p1 = cv2.resize(rgb_m, (pw, ph), interpolation=cv2.INTER_LINEAR)
            p2 = cv2.resize(amp_ov, (pw, ph), interpolation=cv2.INTER_LINEAR)
            p3 = cv2.resize(dep_ov, (pw, ph), interpolation=cv2.INTER_LINEAR)
            for img, lbl in ((p1, f"Model RGB ({rgb_m.shape[1]}x{rgb_m.shape[0]})"), (p2, "Amp Overlay"), (p3, "Depth Overlay")):
                cv2.rectangle(img, (0, 0), (pw, 28), (0, 0, 0), -1)
                cv2.putText(img, lbl, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            panels = np.hstack([p1, p2, p3])
            w = panels.shape[1]

            # Prediction banner with live probability bar
            top = np.zeros((68, w, 3), dtype=np.uint8)
            top[:] = (20, 40, 195) if is_water else (50, 125, 35)
            verdict = f"WATER DETECTED   {p_water*100:5.1f}%" if is_water else f"NO WATER (DRY)   {(1.0-p_water)*100:5.1f}%"
            cv2.putText(top, verdict, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (255, 255, 255), 3, cv2.LINE_AA)

            # Probability gauge on right side of top banner
            gx0, gy0, gx1, gy1 = w - 340, 18, w - 20, 50
            cv2.rectangle(top, (gx0, gy0), (gx1, gy1), (255, 255, 255), 2)
            fill_x = gx0 + int(round((gx1 - gx0) * np.clip(p_water, 0.0, 1.0)))
            cv2.rectangle(top, (gx0 + 2, gy0 + 2), (max(gx0 + 2, fill_x - 2), gy1 - 2), (60, 220, 255), -1)
            th_x = gx0 + int(round((gx1 - gx0) * args.threshold))
            cv2.line(top, (th_x, gy0 - 4), (th_x, gy1 + 4), (0, 255, 255), 2)

            bot = np.full((46, w, 3), 24, dtype=np.uint8)
            info = (
                f"Model: {args.model.name} ({channels}ch, a={amp_mode}, d={depth_mode}, {clf.backend}) | "
                f"Infer: {infer_ms:.1f} ms | {fps:.1f} FPS | "
                f"raw_water={p_water_raw*100:.1f}% | Smooth:{'ON' if smooth_on else 'OFF'} | "
                f"[s]Smooth [c]Amp [SPACE]Shot [q]Quit"
            )
            cv2.putText(bot, info, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

            vis = np.vstack([top, panels, bot])
            cv2.imshow(win_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                smooth_on = not smooth_on
            elif key == ord("c"):
                amp_scale = "log" if amp_scale == "p1_99" else "p1_99"
            elif key == 32:
                shot_dir.mkdir(parents=True, exist_ok=True)
                p = shot_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{'water' if is_water else 'dry'}.png"
                cv2.imwrite(str(p), vis)
                print(f"[SHOT] Saved {p}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        ros_thread.join(timeout=1.0)


def main():
    parser = argparse.ArgumentParser(description="Live 3ch/5ch/6ch floor water detection demo.")
    parser.add_argument(
        "--model",
        type=Path,
        default=REPO_DIR / "runs" / "exp_5ch" / "best_5ch.onnx",
        help="Path to trained ONNX model",
    )
    parser.add_argument("--channels", type=int, default=None, choices=[3, 4, 5, 6], help="Auto-detected from meta if omitted")
    parser.add_argument("--amp-mode", default=None, choices=list(AMP_MODES), help="Auto-detected from meta if omitted")
    parser.add_argument("--depth-mode", default=None, choices=list(DEPTH_MODES), help="Auto-detected from meta if omitted")
    parser.add_argument("--floor-lut", type=Path, default=DEFAULT_FLOOR_LUT, help="Path to calib/floor_lut.npz")
    parser.add_argument("--camera", type=int, default=None, help="Override /dev/video<N> (auto-detects if omitted)")
    parser.add_argument("--topic-prefix", default="", help="Auto-discovers /ilidar_lite_* if omitted")
    parser.add_argument("--threshold", type=float, default=0.5, help="Water probability threshold (default: 0.5)")
    parser.add_argument("--offline-npz", type=Path, default=None, help="Run offline single-sample inference test")
    args = parser.parse_args()

    channels, amp_mode, depth_mode = resolve_model_config(args.model, args.channels, args.amp_mode, args.depth_mode)
    if args.offline_npz is not None:
        run_offline_npz(args.model, args.offline_npz, channels, amp_mode, depth_mode, args.floor_lut)
    else:
        run_live(args, channels, amp_mode, depth_mode)


if __name__ == "__main__":
    main()
