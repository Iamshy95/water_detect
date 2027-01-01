#!/usr/bin/env python3
"""Fast interactive 3-class + Ignore mask labeler (RGB + ToF Amp/Depth side-by-side).

Supports both 3-class semantic labeling and 2-class water-only compatibility:
  Class 0   : Floor  (default background, automatic)
  Class 1   : Water  (Green)   -> key [1]
  Class 2   : Other  (Orange)  -> key [2]  (objects, walls, thresholds, furniture)
  Class 255 : Ignore (Magenta) -> key [3]  (unjudgeable pixels, excluded from train/eval)

Saved masks (never modifies raw .npz files):
  - <data>/masks/semantic/<cls>/<sample_id>.png  (uint8: 0, 1, 2, 255)
  - <data>/masks/water/<sample_id>.png           (uint8: 0/255 binary water, for water samples)
  - <data>/masks/other/<cls>/<sample_id>.png     (uint8: 0/255 binary other)
  - <data>/masks/hard_samples.txt                (flagged hard-to-judge samples via [f])

Modes:
  [l] LASSO (default) : Left-drag loop -> release to FILL active class!
                        Right-drag loop -> release to ERASE back to Floor(0)!
  [p] POLYGON         : Left-click vertices -> Right-click or ENTER to fill active class.
  [b] BRUSH           : Left-drag paint active class, Right-drag erase ('[' / ']' size).
  [m] BOX-AUTO        : Left-drag tight box around puddle -> auto-segments dark water inside box.

Keys:
  1 / 2 / 3   : Active class = WATER(1) / OTHER(2) / IGNORE(255)
  v / h       : Cycle ToF view (Amp 2D/1D-X/Raw/Depth) / Toggle Bright RGB
  f           : Toggle [HARD] flag (saved to masks/hard_samples.txt)
  SPACE / d   : Save masks and go to NEXT image
  a / n       : PREVIOUS image / SKIP without saving
  z / c / o   : Undo / Clear current mask / Toggle overlay opacity
  q / ESC     : Quit (auto-resumes at first unlabeled image next run)
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from preprocess import DEFAULT_DATASET_DIR, DEFAULT_FLOOR_LUT, FloorLutAligner, colorize_depth

CLS_FLOOR = 0
CLS_WATER = 1
CLS_OTHER = 2
CLS_IGNORE = 255

CLASS_INFO = {
    CLS_FLOOR: ("FLOOR/ERASE (0)", (210, 210, 210)),  # Gray (Eraser)
    CLS_WATER: ("WATER (1)", (30, 230, 60)),          # BGR Green
    CLS_OTHER: ("OTHER (2)", (30, 145, 255)),         # BGR Orange
    CLS_IGNORE: ("IGNORE (255)", (215, 70, 230)),     # BGR Magenta
}


def compute_amp_gauss_ratio(amp_raw_u16: np.ndarray, crop: Tuple[int, int, int, int]) -> np.ndarray:
    a = amp_raw_u16.astype(np.float32)
    bg = cv2.GaussianBlur(a, (0, 0), sigmaX=15, sigmaY=15)
    ratio = a / (bg + np.float32(1.0)) - np.float32(1.0)
    x0, y0, x1, y1 = crop
    return ratio[y0:y1, x0:x1].astype(np.float32)


def box_auto_segment(ratio: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Segment dark puddle pixels STRICTLY inside the user-drawn box (cannot leak outside)."""
    h, w = ratio.shape
    xa, xb = max(0, min(x0, x1)), min(w, max(x0, x1) + 1)
    ya, yb = max(0, min(y0, y1)), min(h, max(y0, y1) + 1)
    out = np.zeros((h, w), dtype=np.uint8)
    if xb - xa < 4 or yb - ya < 4:
        return out

    patch = cv2.GaussianBlur(ratio[ya:yb, xa:xb], (3, 3), 0.7)
    border = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]])
    bg_med = float(np.median(border))
    fg_min = float(np.percentile(patch, 15))
    thresh = 0.55 * bg_med + 0.45 * fg_min
    cand = (patch < min(thresh, bg_med - 0.015)).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if num_lbl > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cand = np.where(labels == best, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(cand, contours, -1, 255, thickness=-1)
    out[ya:yb, xa:xb] = cand
    return out


def save_semantic_bundle(
    data_dir: Path,
    npz_path: Path,
    cls_folder: str,
    sem_mask: np.ndarray,
) -> Dict[str, Path]:
    """Save combined 3-class semantic mask + separate binary water & other masks."""
    sem_dir = data_dir / "masks" / "semantic" / cls_folder
    other_dir = data_dir / "masks" / "other" / cls_folder
    water_dir = data_dir / "masks" / "water"
    sem_dir.mkdir(parents=True, exist_ok=True)
    other_dir.mkdir(parents=True, exist_ok=True)
    water_dir.mkdir(parents=True, exist_ok=True)

    stem = npz_path.stem
    sem_p = sem_dir / f"{stem}.png"
    other_p = other_dir / f"{stem}.png"
    cv2.imwrite(str(sem_p), sem_mask.astype(np.uint8))

    other_bin = np.where(sem_mask == CLS_OTHER, 255, 0).astype(np.uint8)
    cv2.imwrite(str(other_p), other_bin)

    out = {"semantic": sem_p, "other": other_p}
    # Always write binary water mask for water samples (and if any water pixel was painted)
    water_bin = np.where(sem_mask == CLS_WATER, 255, 0).astype(np.uint8)
    if cls_folder == "water" or water_bin.max() > 0:
        water_p = water_dir / f"{stem}.png"
        cv2.imwrite(str(water_p), water_bin)
        out["water"] = water_p
    return out


def load_semantic_mask(
    data_dir: Path,
    npz_path: Path,
    cls_folder: str,
    shape: Tuple[int, int],
) -> Tuple[np.ndarray, bool]:
    """Load existing semantic mask (or migrate legacy binary water mask). Returns (mask, existed)."""
    stem = npz_path.stem
    sem_p = data_dir / "masks" / "semantic" / cls_folder / f"{stem}.png"
    if sem_p.exists():
        m = cv2.imread(str(sem_p), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.shape == shape:
            return m.astype(np.uint8), True

    # Legacy 2-class fallback for water samples
    if cls_folder == "water":
        legacy_p = data_dir / "masks" / "water" / f"{stem}.png"
        if legacy_p.exists():
            m = cv2.imread(str(legacy_p), cv2.IMREAD_GRAYSCALE)
            if m is not None and m.shape == shape:
                return np.where(m > 127, CLS_WATER, CLS_FLOOR).astype(np.uint8), True

    return np.zeros(shape, dtype=np.uint8), False


class MaskLabeler:
    def __init__(
        self,
        data_dir: Path,
        scope: str = "all",
        scene_filter: str = "",
        review: bool = False,
        floor_lut: Path = DEFAULT_FLOOR_LUT,
    ):
        self.data_dir = data_dir
        self.scope = scope
        self.hard_path = data_dir / "masks" / "hard_samples.txt"
        self.hard_path.parent.mkdir(parents=True, exist_ok=True)
        self.hard_stems: Set[str] = self._load_hard_stems()

        aligner = FloorLutAligner(floor_lut)
        self.crop = aligner.crop
        self.h, self.w = aligner.out_h, aligner.out_w  # 160, 218
        self.scale = 3
        self.pw, self.ph = self.w * self.scale, self.h * self.scale  # 654 x 480 per panel

        # Precompute high-res (654x480) LUT maps directly into 1280x960 raw_rgb for razor-sharp labeling
        with np.load(floor_lut, allow_pickle=True) as fl:
            x0, y0, x1, y1 = self.crop
            u_full = fl["floor_u_map"].astype(np.float32)[y0:y1, x0:x1]
            v_full = fl["floor_v_map"].astype(np.float32)[y0:y1, x0:x1]
        self._u_hi = cv2.resize(u_full, (self.pw, self.ph), interpolation=cv2.INTER_LINEAR)
        self._v_hi = cv2.resize(v_full, (self.pw, self.ph), interpolation=cv2.INTER_LINEAR)
        self._rgb_src_hi = False

        # Collect target (cls_folder, npz_path) entries
        entries: List[Tuple[str, Path]] = []
        folders = ["water", "no_water"] if scope == "all" else [scope]
        for fld in folders:
            d = data_dir / fld
            if d.exists():
                for p in sorted(d.glob("*.npz")):
                    entries.append((fld, p))

        if scene_filter:
            wanted = {s.strip().lower() for s in scene_filter.split(",") if s.strip()}
            filtered: List[Tuple[str, Path]] = []
            for fld, p in entries:
                with np.load(p, allow_pickle=True) as d:
                    sc = str(d["scene"]).lower() if "scene" in d else ""
                    pl = str(d["place_id"]).lower() if "place_id" in d else ""
                if sc in wanted or pl in wanted:
                    filtered.append((fld, p))
            entries = filtered

        if not entries:
            raise SystemExit(f"No .npz files found in {data_dir} (scope={scope!r}, scene={scene_filter!r})")

        self.entries = entries
        self.idx = 0
        if not review:
            for i, (fld, p) in enumerate(self.entries):
                if not self._is_labeled(fld, p):
                    self.idx = i
                    break

        self.mode = "lasso"        # "lasso" | "poly" | "brush" | "box"
        self.active_cls = CLS_WATER
        self.view_idx = 0          # 0=2D Gauss Gray, 1=2D Gauss Inferno, 2=1D-X Inferno, 3=Amp sqrt, 4=Depth
        self.bright_rgb = False
        self.brush_r = 6
        self.overlay_alpha = 0.45
        self.mouse_xy = (self.w // 2, self.h // 2)

        self.drawing_l = False
        self.drawing_r = False
        self.lasso_pts: List[Tuple[int, int]] = []
        self.poly_pts: List[Tuple[int, int]] = []
        self.box_start: Optional[Tuple[int, int]] = None
        self._warned_empty_water = False

        self.mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.history: List[np.ndarray] = []
        self.rgb_disp = np.zeros((self.ph, self.pw, 3), dtype=np.uint8)
        self.tof_disp = np.zeros((self.ph, self.pw, 3), dtype=np.uint8)
        self.ratio = np.zeros((self.h, self.w), dtype=np.float32)
        self.cur_meta = ""
        self.status = "Ready. [1]Water [2]Other [3]Ignore | L-drag=FILL, R-drag=ERASE"

        self._load_current()

    def _load_hard_stems(self) -> Set[str]:
        if not self.hard_path.exists():
            return set()
        return {ln.strip() for ln in self.hard_path.read_text(encoding="utf-8").splitlines() if ln.strip()}

    def _save_hard_stems(self):
        self.hard_path.write_text("\n".join(sorted(self.hard_stems)) + ("\n" if self.hard_stems else ""), encoding="utf-8")

    def _is_labeled(self, fld: str, p: Path) -> bool:
        sem_p = self.data_dir / "masks" / "semantic" / fld / f"{p.stem}.png"
        if sem_p.exists():
            return True
        if self.scope == "water" and fld == "water":
            return (self.data_dir / "masks" / "water" / f"{p.stem}.png").exists()
        return False

    def _done_count(self) -> int:
        return sum(1 for fld, p in self.entries if self._is_labeled(fld, p))

    def _load_current(self):
        fld, p = self.entries[self.idx]
        with np.load(p, allow_pickle=True) as d:
            rgb = d["rgb_aligned"]
            amp_raw = d["amplitude_raw"]
            amp_al = d["amplitude_aligned"] if "amplitude_aligned" in d else amp_raw[self.crop[1]:self.crop[3], self.crop[0]:self.crop[2]]
            dep_al = d["depth_aligned"]
            place = str(d["place_id"]) if "place_id" in d else (str(d["scene"]) if "scene" in d else "unknown")
            ft = str(d["floor_type"]) if "floor_type" in d else ""
            lt = str(d["lighting"]) if "lighting" in d else ""
            wa = str(d["water_amount"]) if "water_amount" in d else fld
            di = str(d["distance"]) if "distance" in d else ""
            ob = bool(d["has_object"]) if "has_object" in d else False
            parts = [place]
            if ft:
                parts.append(ft)
            parts.append(f"w={wa}")
            if lt:
                parts.append(f"lt={lt}")
            if di:
                parts.append(f"d={di}")
            if "has_object" in d:
                parts.append(f"obj={'Y' if ob else 'N'}")
            self.cur_meta = " | ".join(parts)

        self.ratio = compute_amp_gauss_ratio(amp_raw, self.crop)
        self._rgb_raw_aligned = rgb
        # Use full-res 1280x960 raw_rgb warped cleanly to 654x480 if available
        raw_jpg = self.data_dir / "raw_rgb" / fld / f"{p.stem}.jpg"
        self._rgb_hires = None
        if raw_jpg.exists():
            raw_bgr = cv2.imread(str(raw_jpg), cv2.IMREAD_COLOR)
            if raw_bgr is not None:
                if (raw_bgr.shape[1], raw_bgr.shape[0]) != (1280, 960):
                    raw_bgr = cv2.resize(raw_bgr, (1280, 960), interpolation=cv2.INTER_AREA)
                self._rgb_hires = cv2.remap(
                    raw_bgr,
                    self._u_hi,
                    self._v_hi,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
        self._rgb_src_hi = self._rgb_hires is not None
        self._amp_raw_u16 = amp_raw
        self._amp_aligned_u16 = amp_al
        self._dep_aligned_u16 = dep_al
        self._refresh_views()

        self.mask, existed = load_semantic_mask(self.data_dir, p, fld, (self.h, self.w))
        # Smart default active class: WATER(1) on water images, OTHER(2) on no_water images
        self.active_cls = CLS_WATER if fld == "water" else CLS_OTHER
        self._warned_empty_water = False

        if existed:
            self.status = "Loaded existing mask. Edit or press SPACE to confirm."
        elif fld == "no_water":
            self.status = "DRY sample -> Paint [2]OTHER (objects/walls) or press SPACE if all-floor."
        else:
            self.status = "WATER sample -> Paint [1]WATER, then [2]OTHER if objects/walls present."

        self.history = []
        self.lasso_pts = []
        self.poly_pts = []
        self.box_start = None
        self.drawing_l = False
        self.drawing_r = False

    def _refresh_views(self):
        if self._rgb_hires is not None:
            rgb = self._rgb_hires
            if self.bright_rgb:
                rgb = np.clip(rgb.astype(np.float32) * 2.4 + 20.0, 0, 255).astype(np.uint8)
            self.rgb_disp = rgb.copy()
        else:
            rgb = self._rgb_raw_aligned
            if self.bright_rgb:
                rgb = np.clip(rgb.astype(np.float32) * 2.4 + 20.0, 0, 255).astype(np.uint8)
            self.rgb_disp = cv2.resize(rgb, (self.pw, self.ph), interpolation=cv2.INTER_LINEAR)

        if self.view_idx == 0:
            u8 = (np.clip((self.ratio + 0.22) / 0.44, 0.0, 1.0) * 255.0).astype(np.uint8)
            tof_bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
            self._tof_title = "Amp 2D Gauss (Gray) [v]=switch"
        elif self.view_idx == 1:
            u8 = (np.clip((self.ratio + 0.22) / 0.44, 0.0, 1.0) * 255.0).astype(np.uint8)
            tof_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
            self._tof_title = "Amp 2D Gauss (Inferno) [v]=switch"
        elif self.view_idx == 2:
            a = self._amp_raw_u16.astype(np.float32)
            bg = cv2.GaussianBlur(a, (0, 0), sigmaX=25, sigmaY=0.01)
            x0, y0, x1, y1 = self.crop
            r1d = (a / (bg + 1.0) - 1.0)[y0:y1, x0:x1]
            u8 = (np.clip((r1d + 0.22) / 0.44, 0.0, 1.0) * 255.0).astype(np.uint8)
            tof_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
            self._tof_title = "Amp 1D-X Gauss (Inferno) [v]=switch"
        elif self.view_idx == 3:
            a = self._amp_aligned_u16.astype(np.float32)
            s = np.sqrt(a)
            valid = self._amp_aligned_u16 > 0
            lo = float(np.percentile(s[valid], 1)) if np.any(valid) else 0.0
            hi = max(float(np.percentile(s[valid], 99)) if np.any(valid) else 1.0, lo + 1.0)
            u8 = (np.clip((s - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
            tof_bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
            self._tof_title = "Amp Raw sqrt (Gray) [v]=switch"
        else:
            tof_bgr = colorize_depth(self._dep_aligned_u16)
            self._tof_title = "Depth (Colorized - spot walls/objects) [v]=switch"
        self.tof_disp = cv2.resize(tof_bgr, (self.pw, self.ph), interpolation=cv2.INTER_LINEAR)

    def _push_undo(self):
        self.history.append(self.mask.copy())
        if len(self.history) > 30:
            self.history.pop(0)

    def _save_current(self, allow_empty_water: bool = False) -> bool:
        fld, p = self.entries[self.idx]
        has_water = bool(np.any(self.mask == CLS_WATER))
        if fld == "water" and not has_water and not allow_empty_water and not self._warned_empty_water:
            self._warned_empty_water = True
            self.status = "WARN: 0 WATER(1) pixels! Paint water, press [f] hard, or press SPACE again to save."
            return False
        save_semantic_bundle(self.data_dir, p, fld, self.mask)
        self._warned_empty_water = False
        return True

    def _screen_to_img(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        # 54px top status bar + 26px separate panel header bar (no pixels covered!)
        y_img = y - 80
        if y_img < 0 or y_img >= self.ph:
            return None
        x_local = x if x < self.pw else (x - self.pw)
        if x_local < 0 or x_local >= self.pw:
            return None
        ix = int(np.clip(x_local // self.scale, 0, self.w - 1))
        iy = int(np.clip(y_img // self.scale, 0, self.h - 1))
        return ix, iy

    def _finish_poly(self):
        if len(self.poly_pts) >= 3:
            self._push_undo()
            pts = np.array(self.poly_pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(self.mask, [pts], int(self.active_cls))
            cname = CLASS_INFO[self.active_cls][0]
            self.status = f"Filled {cname} polygon ({len(self.poly_pts)} pts)."
        self.poly_pts = []

    def _mask_summary(self) -> str:
        w_pct = float((self.mask == CLS_WATER).mean() * 100.0)
        o_pct = float((self.mask == CLS_OTHER).mean() * 100.0)
        i_pct = float((self.mask == CLS_IGNORE).mean() * 100.0)
        s = f"W:{w_pct:.1f}% O:{o_pct:.1f}%"
        if i_pct > 0:
            s += f" Ign:{i_pct:.1f}%"
        return s

    def on_mouse(self, event, x, y, flags, param):
        pos = self._screen_to_img(x, y)
        if pos is not None:
            self.mouse_xy = pos

        if event == cv2.EVENT_MOUSEWHEEL and self.mode == "brush":
            self.brush_r = int(np.clip(self.brush_r + (1 if flags > 0 else -1), 1, 30))
            return

        if pos is None:
            return
        ix, iy = pos

        if self.mode == "lasso":
            if event == cv2.EVENT_LBUTTONDOWN:
                self.drawing_l = True
                self.drawing_r = False
                self.lasso_pts = [(ix, iy)]
            elif event == cv2.EVENT_RBUTTONDOWN:
                self.drawing_r = True
                self.drawing_l = False
                self.lasso_pts = [(ix, iy)]
            elif event == cv2.EVENT_MOUSEMOVE and (self.drawing_l or self.drawing_r):
                if not self.lasso_pts or (abs(ix - self.lasso_pts[-1][0]) + abs(iy - self.lasso_pts[-1][1]) >= 1):
                    self.lasso_pts.append((ix, iy))
            elif event == cv2.EVENT_LBUTTONUP and self.drawing_l:
                self.drawing_l = False
                if len(self.lasso_pts) >= 3:
                    self._push_undo()
                    pts = np.array(self.lasso_pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(self.mask, [pts], int(self.active_cls))
                    cname = CLASS_INFO[self.active_cls][0]
                    self.status = f"Filled {cname} -> {self._mask_summary()} (SPACE=Save+Next, z=Undo)"
                self.lasso_pts = []
            elif event == cv2.EVENT_RBUTTONUP and self.drawing_r:
                self.drawing_r = False
                if len(self.lasso_pts) >= 3:
                    self._push_undo()
                    pts = np.array(self.lasso_pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(self.mask, [pts], CLS_FLOOR)
                    self.status = f"Erased loop to FLOOR(0) -> {self._mask_summary()}"
                self.lasso_pts = []

        elif self.mode == "poly":
            if event == cv2.EVENT_LBUTTONDOWN:
                self.poly_pts.append((ix, iy))
                self.status = f"POLY ({CLASS_INFO[self.active_cls][0]}): {len(self.poly_pts)} pts (R-click/Enter=fill)"
            elif event == cv2.EVENT_RBUTTONDOWN:
                self._finish_poly()

        elif self.mode == "brush":
            if event == cv2.EVENT_LBUTTONDOWN:
                self._push_undo()
                self.drawing_l = True
                cv2.circle(self.mask, (ix, iy), self.brush_r, int(self.active_cls), -1)
            elif event == cv2.EVENT_RBUTTONDOWN:
                self._push_undo()
                self.drawing_r = True
                cv2.circle(self.mask, (ix, iy), self.brush_r, CLS_FLOOR, -1)
            elif event == cv2.EVENT_MOUSEMOVE:
                if self.drawing_l:
                    cv2.circle(self.mask, (ix, iy), self.brush_r, int(self.active_cls), -1)
                elif self.drawing_r:
                    cv2.circle(self.mask, (ix, iy), self.brush_r, CLS_FLOOR, -1)
            elif event == cv2.EVENT_LBUTTONUP:
                self.drawing_l = False
            elif event == cv2.EVENT_RBUTTONUP:
                self.drawing_r = False

        elif self.mode == "box":
            if event == cv2.EVENT_LBUTTONDOWN:
                self.box_start = (ix, iy)
            elif event == cv2.EVENT_LBUTTONUP and self.box_start is not None:
                x0, y0 = self.box_start
                self.box_start = None
                seg = box_auto_segment(self.ratio, x0, y0, ix, iy)
                if seg.max() > 0:
                    self._push_undo()
                    self.mask[seg > 0] = int(self.active_cls)
                    self.status = f"BOX-AUTO ({CLASS_INFO[self.active_cls][0]}) -> {self._mask_summary()}"
                else:
                    self.status = "BOX-AUTO found no dark puddle in box (try [l] Lasso)."
            elif event == cv2.EVENT_RBUTTONDOWN:
                self._push_undo()
                self.drawing_r = True
                cv2.circle(self.mask, (ix, iy), self.brush_r, CLS_FLOOR, -1)
            elif event == cv2.EVENT_MOUSEMOVE and self.drawing_r:
                cv2.circle(self.mask, (ix, iy), self.brush_r, CLS_FLOOR, -1)
            elif event == cv2.EVENT_RBUTTONUP:
                self.drawing_r = False

    def _render(self) -> np.ndarray:
        mask_big = cv2.resize(self.mask, (self.pw, self.ph), interpolation=cv2.INTER_NEAREST)
        cls_masks = {c: (mask_big == c) for c in (CLS_WATER, CLS_OTHER, CLS_IGNORE)}
        cls_contours = {}
        for c, bmask in cls_masks.items():
            if np.any(bmask):
                cnts, _ = cv2.findContours(bmask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cls_contours[c] = cnts

        active_color = CLASS_INFO[self.active_cls][1]

        def paint_overlay(base_img: np.ndarray, title: str) -> np.ndarray:
            vis = base_img.copy()
            if self.overlay_alpha > 0:
                painted = vis.copy()
                any_px = False
                for c in (CLS_WATER, CLS_OTHER, CLS_IGNORE):
                    bgr = CLASS_INFO[c][1]
                    if np.any(cls_masks[c]):
                        painted[cls_masks[c]] = bgr
                        any_px = True
                if any_px:
                    vis = cv2.addWeighted(vis, 1.0 - self.overlay_alpha, painted, self.overlay_alpha, 0)
            for c, cnts in cls_contours.items():
                cv2.drawContours(vis, cnts, -1, CLASS_INFO[c][1], 2)

            if self.mode == "lasso" and len(self.lasso_pts) >= 2:
                color = active_color if self.drawing_l else (240, 240, 240)
                pts = np.array([(px * self.scale + 1, py * self.scale + 1) for px, py in self.lasso_pts], dtype=np.int32)
                cv2.polylines(vis, [pts], False, color, 2, cv2.LINE_AA)

            if self.mode == "poly" and self.poly_pts:
                spts = [(px * self.scale + 1, py * self.scale + 1) for px, py in self.poly_pts]
                for i in range(len(spts) - 1):
                    cv2.line(vis, spts[i], spts[i + 1], active_color, 2)
                mx, my = self.mouse_xy[0] * self.scale + 1, self.mouse_xy[1] * self.scale + 1
                cv2.line(vis, spts[-1], (mx, my), active_color, 1)
                for pt in spts:
                    cv2.circle(vis, pt, 4, active_color, -1)

            if self.mode == "box" and self.box_start is not None:
                p0 = (self.box_start[0] * self.scale + 1, self.box_start[1] * self.scale + 1)
                p1 = (self.mouse_xy[0] * self.scale + 1, self.mouse_xy[1] * self.scale + 1)
                cv2.rectangle(vis, p0, p1, active_color, 2)

            cx, cy = self.mouse_xy[0] * self.scale + 1, self.mouse_xy[1] * self.scale + 1
            if self.mode == "brush":
                cv2.circle(vis, (cx, cy), self.brush_r * self.scale, active_color, 1)
            else:
                cv2.drawMarker(vis, (cx, cy), active_color, cv2.MARKER_CROSS, 12, 1)

            hdr = np.full((26, self.pw, 3), 12, dtype=np.uint8)
            cv2.putText(hdr, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            return np.vstack([hdr, vis])

        rgb_lbl = "RGB High-Res (1280->654x480)" if self._rgb_src_hi else "RGB (218x160)"
        left = paint_overlay(self.rgb_disp, f"{rgb_lbl} [h]=bright" + (" ON" if self.bright_rgb else ""))
        right = paint_overlay(self.tof_disp, getattr(self, "_tof_title", "Amp 2D Gauss"))
        body = np.hstack([left, right])
        w_tot = body.shape[1]

        top = np.full((54, w_tot, 3), 24, dtype=np.uint8)
        fld, p = self.entries[self.idx]
        saved_tag = "[SAVED]" if self._is_labeled(fld, p) else "[NEW]"
        hard_tag = " [HARD]" if p.stem in self.hard_stems else ""
        cls_name, cls_bgr = CLASS_INFO[self.active_cls]

        # Active class badge on top-right
        cv2.rectangle(top, (w_tot - 230, 6), (w_tot - 10, 48), cls_bgr, -1)
        cv2.putText(top, f"CLASS: {cls_name}", (w_tot - 218, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (10, 10, 10), 2, cv2.LINE_AA)

        cv2.putText(
            top,
            f"[{self.idx+1}/{len(self.entries)}] {saved_tag}{hard_tag} ({self.cur_meta}) | Done: {self._done_count()}/{len(self.entries)} | {self._mask_summary()}",
            (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 255, 190), 1, cv2.LINE_AA,
        )
        mode_txt = {
            "lasso": "[l] LASSO",
            "poly": "[p] POLY",
            "brush": f"[b] BRUSH(r={self.brush_r})",
            "box": "[m] BOX-AUTO",
        }[self.mode]
        cv2.putText(
            top,
            f"{mode_txt} | {self.status}",
            (12, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 230, 140), 1, cv2.LINE_AA,
        )

        bot = np.full((34, w_tot, 3), 20, dtype=np.uint8)
        cv2.putText(
            bot,
            "[0]Erase [1]Water [2]Other [3]Ignore | [l]Lasso [p]Poly [b]Brush | [v]View [h]Bright [f]Hard | [z]Undo [c]Clear | [SPACE]Save+Next [<-/a]Prev [->/n]Skip [q]Quit",
            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA,
        )
        return np.vstack([top, body, bot])

    def run(self):
        win = "3-Class Water Mask Labeler"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, self.on_mouse)
        try:
            while True:
                cv2.imshow(win, self._render())
                raw_key = cv2.waitKeyEx(20)
                if raw_key == -1:
                    continue

                # Check extended special keys BEFORE masking to 8-bit ASCII
                # (X11 Left Arrow 0xFF51 & 0xFF == 0x51 == 'Q' would otherwise trigger quit!)
                if raw_key in (65361, 2424832, 65288, 8):  # Left Arrow / Backspace
                    if self.idx > 0:
                        self.idx -= 1
                        self._load_current()
                    else:
                        self.status = "Already at first image (#1)."
                    continue
                if raw_key in (65363, 2555904):  # Right Arrow
                    if self.idx + 1 < len(self.entries):
                        self.idx += 1
                        self._load_current()
                    else:
                        self.status = "Already at last image."
                    continue
                if raw_key >= 256:
                    continue

                key = raw_key
                if ord("A") <= key <= ord("Z"):
                    key = key + 32

                if key in (ord("q"), 27):
                    if self.mask.max() > 0:
                        self._save_current(allow_empty_water=True)
                    break
                elif key == ord("a"):
                    if self.idx > 0:
                        self.idx -= 1
                        self._load_current()
                    else:
                        self.status = "Already at first image (#1)."
                elif key == ord("n"):
                    if self.idx + 1 < len(self.entries):
                        self.idx += 1
                        self._load_current()
                    else:
                        self.status = "Already at last image."
                elif key == ord("0"):
                    self.active_cls = CLS_FLOOR
                    self.status = "Active class -> FLOOR / ERASER (0) [L-drag to erase]"
                elif key == ord("1"):
                    self.active_cls = CLS_WATER
                    self.status = "Active class -> WATER (1) [Green]"
                elif key == ord("2"):
                    self.active_cls = CLS_OTHER
                    self.status = "Active class -> OTHER (2) [Orange: objects/walls/thresholds]"
                elif key == ord("3"):
                    self.active_cls = CLS_IGNORE
                    self.status = "Active class -> IGNORE (255) [Magenta: ambiguous pixels]"
                elif key == ord("l"):
                    self.mode = "lasso"
                    self.poly_pts = []
                    self.box_start = None
                    self.status = f"LASSO ({CLASS_INFO[self.active_cls][0]}): L-drag=FILL, R-drag=ERASE."
                elif key == ord("p"):
                    self.mode = "poly"
                    self.lasso_pts = []
                    self.box_start = None
                    self.status = f"POLYGON ({CLASS_INFO[self.active_cls][0]}): L-click pts, R-click/Enter=fill."
                elif key == ord("b"):
                    self.mode = "brush"
                    self.lasso_pts = []
                    self.poly_pts = []
                    self.box_start = None
                    self.status = f"BRUSH ({CLASS_INFO[self.active_cls][0]}): L-drag paint, R-drag erase."
                elif key == ord("m"):
                    self.mode = "box"
                    self.lasso_pts = []
                    self.poly_pts = []
                    self.status = "BOX-AUTO: L-drag tight box around dark water."
                elif key in (13, 10):
                    if self.mode == "poly":
                        self._finish_poly()
                elif key == ord("["):
                    self.brush_r = max(1, self.brush_r - 1)
                elif key == ord("]"):
                    self.brush_r = min(30, self.brush_r + 1)
                elif key == ord("z"):
                    if self.mode == "poly" and self.poly_pts:
                        self.poly_pts.pop()
                    elif self.history:
                        self.mask = self.history.pop()
                        self.status = f"Undone -> {self._mask_summary()}"
                elif key == ord("c"):
                    self._push_undo()
                    self.mask[:] = CLS_FLOOR
                    self.poly_pts = []
                    self.lasso_pts = []
                    self.status = "Cleared entire mask to FLOOR(0)."
                elif key == ord("o"):
                    self.overlay_alpha = 0.0 if self.overlay_alpha > 0.2 else 0.45
                elif key == ord("v"):
                    self.view_idx = (self.view_idx + 1) % 5
                    self._refresh_views()
                elif key == ord("h"):
                    self.bright_rgb = not self.bright_rgb
                    self._refresh_views()
                elif key == ord("f"):
                    stem = self.entries[self.idx][1].stem
                    if stem in self.hard_stems:
                        self.hard_stems.remove(stem)
                        self.status = "Removed [HARD] flag."
                    else:
                        self.hard_stems.add(stem)
                        self.status = "Flagged as [HARD] -> saved to masks/hard_samples.txt"
                    self._save_hard_stems()
                elif key in (32, ord("d")):
                    if self.mode == "poly" and len(self.poly_pts) >= 3:
                        self._finish_poly()
                    if self._save_current():
                        if self.idx + 1 < len(self.entries):
                            self.idx += 1
                            self._load_current()
                        else:
                            self.status = f"ALL DONE! ({self._done_count()}/{len(self.entries)} saved). Press q to exit."
        finally:
            cv2.destroyAllWindows()
            print(f"[DONE] Labeled masks in {self.data_dir / 'masks'}: {self._done_count()}/{len(self.entries)} (hard={len(self.hard_stems)})")


def main():
    parser = argparse.ArgumentParser(description="Fast 3-class + Ignore RGB/ToF mask labeler.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_DIR, help="Dataset dir (e.g. dataset_v2)")
    parser.add_argument("--scope", choices=("all", "water", "no_water"), default="all", help="Which class folders to label (default: all)")
    parser.add_argument("--place", "--scene", dest="scene", default="", help="Optional place_id/scene filter, e.g. 'floor_01'")
    parser.add_argument("--review", action="store_true", help="Start from image #1 even if already labeled")
    parser.add_argument("--floor-lut", type=Path, default=DEFAULT_FLOOR_LUT, help="Path to calib/floor_lut.npz")
    args = parser.parse_args()
    MaskLabeler(args.data, scope=args.scope, scene_filter=args.scene, review=args.review, floor_lut=args.floor_lut).run()


if __name__ == "__main__":
    main()
