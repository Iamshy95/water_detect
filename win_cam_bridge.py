#!/usr/bin/env python3
"""Lightweight Windows-to-WSL2 USB RGB camera bridge (stdlib + OpenCV only).

Run this on Windows when using ROS 2 + HYBO Lite inside WSL2, where /dev/video*
is unavailable. Streams 1280x960 MJPG frames over local HTTP with minimal latency
so `collect_dataset.py` in WSL2 auto-discovers and captures the external USB camera.

Install on Windows (once):
    pip install opencv-python

Usage on Windows:
    python win_cam_bridge.py
    python win_cam_bridge.py --camera 1
    python win_cam_bridge.py --list
"""

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional, Tuple

import cv2


def _backend_flag(backend: str) -> int:
    b = backend.lower()
    if b == "dshow":
        return cv2.CAP_DSHOW
    if b == "msmf":
        return cv2.CAP_MSMF
    if b == "v4l2":
        return cv2.CAP_V4L2
    return cv2.CAP_ANY


def _open_capture(idx: int, width: int, height: int, fps: int, backend: str) -> Optional[Tuple[cv2.VideoCapture, int, int]]:
    backends = [backend]
    if sys.platform == "win32" and backend == "dshow":
        backends.append("any")

    for b in backends:
        flag = _backend_flag(b)
        cap = cv2.VideoCapture(idx, flag) if flag != cv2.CAP_ANY else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(8):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                return cap, w, h
            time.sleep(0.03)
        cap.release()
    return None


def probe_cameras(width: int, height: int, fps: int, backend: str, max_index: int = 6) -> List[Tuple[int, int, int]]:
    """Return list of (index, actual_w, actual_h) for working camera indices."""
    found: List[Tuple[int, int, int]] = []
    for idx in range(max_index):
        res = _open_capture(idx, width, height, fps, backend)
        if res is not None:
            cap, w, h = res
            cap.release()
            found.append((idx, w, h))
    return found


def select_best_camera(found: List[Tuple[int, int, int]], target_w: int, target_h: int) -> int:
    """Prefer external USB camera (idx > 0 with exact target resolution, then exact res, then idx > 0)."""
    for idx, w, h in found:
        if idx > 0 and (w, h) == (target_w, target_h):
            return idx
    for idx, w, h in found:
        if (w, h) == (target_w, target_h):
            return idx
    for idx, _, _ in found:
        if idx > 0:
            return idx
    return found[0][0]


class CameraStreamer:
    """Background capture thread holding only the latest JPEG frame (zero queue lag)."""

    def __init__(self, cap: cv2.VideoCapture, camera_idx: int, width: int, height: int, jpeg_quality: int = 92):
        self.cap = cap
        self.camera_idx = camera_idx
        self.width = width
        self.height = height
        self.jpeg_quality = int(max(50, min(100, jpeg_quality)))

        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self._fps = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        last_t = time.monotonic()
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            ok_enc, buf = cv2.imencode(".jpg", frame, encode_params)
            if not ok_enc:
                continue
            now = time.monotonic()
            dt = max(now - last_t, 1e-4)
            last_t = now
            inst_fps = 1.0 / dt
            with self._cond:
                self.height, self.width = frame.shape[:2]
                self._jpeg = buf.tobytes()
                self._seq += 1
                self._fps = inst_fps if self._fps == 0.0 else (0.9 * self._fps + 0.1 * inst_fps)
                self._cond.notify_all()

    def wait_for_frame(self, last_seq: int, timeout_s: float = 2.0) -> Tuple[Optional[bytes], int]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait_for(lambda: self._seq != last_seq or self._stop.is_set(), timeout=timeout_s)
            return self._jpeg, self._seq

    def latest_jpeg(self) -> Optional[bytes]:
        with self._cond:
            return self._jpeg

    def health_dict(self) -> dict:
        with self._cond:
            return {
                "ok": self._jpeg is not None and not self._stop.is_set(),
                "camera": self.camera_idx,
                "width": self.width,
                "height": self.height,
                "fps": round(self._fps, 1),
                "frames": self._seq,
            }

    def close(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.5)
        self.cap.release()


def make_handler(streamer: CameraStreamer):
    class BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Keep terminal output clean; only show lifecycle logs
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                payload = json.dumps(streamer.health_dict()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return

            if path == "/snapshot.jpg":
                jpg = streamer.latest_jpeg()
                if jpg is None:
                    self.send_error(503, "Camera warming up")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/video":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.end_headers()
                seq = 0
                try:
                    while True:
                        jpg, seq = streamer.wait_for_frame(seq, timeout_s=2.0)
                        if jpg is None:
                            continue
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return

            if path == "/":
                info = streamer.health_dict()
                html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>USB Camera Bridge (camera {info['camera']})</title>
<style>
  body {{ margin: 0; background: #111; color: #eee; font-family: sans-serif; text-align: center; }}
  .bar {{ padding: 12px; background: #1d1d1d; font-size: 14px; }}
  code {{ background: #333; padding: 2px 6px; border-radius: 4px; }}
  img {{ max-width: 96vw; max-height: 86vh; margin-top: 10px; border: 1px solid #333; }}
</style>
</head>
<body>
  <div class="bar">
    <b>USB Camera Bridge</b> | camera=<code>{info['camera']}</code> | {info['width']}x{info['height']}
    | 내장 웹캠이 보이면 <code>python win_cam_bridge.py --camera 1</code> 처럼 번호를 바꿔 실행하세요.
  </div>
  <img src="/video" alt="USB camera stream">
</body>
</html>""".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            self.send_error(404, "Not Found")

    return BridgeHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    default_backend = "dshow" if sys.platform == "win32" else "any"
    parser = argparse.ArgumentParser(description="Stream Windows USB RGB camera to WSL2 over local HTTP MJPEG.")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (auto-selects external USB camera if omitted)")
    parser.add_argument("--list", action="store_true", help="List available camera indices and exit")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0 so WSL2 can connect)")
    parser.add_argument("--port", type=int, default=5000, help="HTTP port (default: 5000)")
    parser.add_argument("--width", type=int, default=1280, help="Requested frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=960, help="Requested frame height (default: 960)")
    parser.add_argument("--fps", type=int, default=30, help="Requested FPS (default: 30)")
    parser.add_argument("--quality", type=int, default=92, help="JPEG quality 50-100 (default: 92)")
    parser.add_argument("--backend", default=default_backend, choices=("dshow", "msmf", "v4l2", "any"))
    args = parser.parse_args()

    if args.list or args.camera is None:
        print("[SCAN] Probing cameras 0..5 ...")
        found = probe_cameras(args.width, args.height, args.fps, args.backend)
        if not found:
            raise SystemExit("No working cameras found. Plug in the USB camera and try again.")
        if args.list:
            for idx, w, h in found:
                print(f"  camera {idx}: {w}x{h}")
            return
        cam_idx = select_best_camera(found, args.width, args.height)
        for idx, w, h in found:
            mark = "  <-- selected" if idx == cam_idx else ""
            print(f"  camera {idx}: {w}x{h}{mark}")
    else:
        cam_idx = args.camera

    res = _open_capture(cam_idx, args.width, args.height, args.fps, args.backend)
    if res is None:
        raise SystemExit(f"Failed to open camera {cam_idx}. Run `python win_cam_bridge.py --list` to inspect cameras.")
    cap, actual_w, actual_h = res

    streamer = CameraStreamer(cap, cam_idx, actual_w, actual_h, jpeg_quality=args.quality)
    # Wait briefly for first encoded JPEG frame
    streamer.wait_for_frame(0, timeout_s=3.0)

    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(streamer))
    print("")
    print(f"[READY] Streaming camera {cam_idx} ({actual_w}x{actual_h}) on http://{args.host}:{args.port}/video")
    print(f"[CHECK] Open http://localhost:{args.port} in Chrome on Windows to verify the external USB camera.")
    print("[WSL2]  Now run `collect_dataset.py` inside WSL2 — it will auto-detect this bridge.")
    print("[NOTE]  If Windows Firewall pops up, allow BOTH Private & Public networks. Press Ctrl+C to stop.")
    if (actual_w, actual_h) != (args.width, args.height):
        print(f"[WARN]  Actual resolution {actual_w}x{actual_h} != {args.width}x{args.height}. Try `--camera 1` if this is the built-in webcam.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[STOP] Shutting down camera bridge...")
    finally:
        server.server_close()
        streamer.close()


if __name__ == "__main__":
    main()
