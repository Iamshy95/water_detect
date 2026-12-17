#!/usr/bin/env python3
"""Transfer-learning MobileNetV2 trainer for 3ch/5ch/6ch floor water detection.

Uses the exact same preprocessing (preprocess.build_model_input) as live_infer.py,
fine-tunes ImageNet-pretrained MobileNetV2, and exports a universal ONNX model
compatible with both ONNX Runtime and OpenCV cv2.dnn.

Example:
  /home/shy/ws/liquid_ws/mobilenet_benchmark/.venv/bin/python train_5ch.py --epochs 20
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from preprocess import (
    AMP_MODES,
    CLASS_NAMES,
    DEFAULT_DATASET_DIR,
    DEFAULT_FLOOR_LUT,
    DEPTH_MODES,
    REPO_DIR,
    build_model_input,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def discover_samples(dataset_dir: Path) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    for label_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = dataset_dir / cls_name
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.glob("*.npz")):
            samples.append((p, label_idx))
    return samples


def stratified_split(
    samples: List[Tuple[Path, int]], val_ratio: float, seed: int
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    rng = random.Random(seed)
    by_cls: Dict[int, List[Tuple[Path, int]]] = {0: [], 1: []}
    for item in samples:
        by_cls[item[1]].append(item)

    train_list: List[Tuple[Path, int]] = []
    val_list: List[Tuple[Path, int]] = []
    for cls_idx in (0, 1):
        items = by_cls[cls_idx]
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) >= 2 else 0
        val_list.extend(items[:n_val])
        train_list.extend(items[n_val:])
    rng.shuffle(train_list)
    rng.shuffle(val_list)
    return train_list, val_list


class WaterNpzDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[Path, int]],
        channels: int = 5,
        amp_mode: str = "raw",
        depth_mode: str = "raw",
        lut_path: Path = DEFAULT_FLOOR_LUT,
        augment: bool = False,
    ):
        self.items = items
        self.channels = channels
        self.amp_mode = amp_mode
        self.depth_mode = depth_mode
        self.lut_path = lut_path
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        d = np.load(path, allow_pickle=True)
        rgb = d["rgb_aligned"]
        depth = d["depth_aligned"]
        amp = d["amplitude_aligned"]
        inten = d["intensity_aligned"] if "intensity_aligned" in d else None

        x = build_model_input(
            rgb, depth, amp, inten,
            channels=self.channels,
            amp_mode=self.amp_mode,
            depth_mode=self.depth_mode,
            lut_path=self.lut_path,
        )

        if self.augment:
            # 1. Random horizontal flip across all channels identically
            if random.random() < 0.5:
                x = np.ascontiguousarray(x[:, :, ::-1])

            # 2. Small random translation (+-4 px) with edge replication
            dy = random.randint(-4, 4)
            dx = random.randint(-4, 4)
            if dy != 0 or dx != 0:
                padded = np.pad(x, ((0, 0), (4, 4), (4, 4)), mode="edge")
                h, w = x.shape[1], x.shape[2]
                x = np.ascontiguousarray(padded[:, 4 + dy : 4 + dy + h, 4 + dx : 4 + dx + w])

            # 3. Mild RGB-only brightness/contrast jitter (does not distort ToF depth/amp)
            gain = np.float32(random.uniform(0.88, 1.12))
            bias = np.float32(random.uniform(-0.12, 0.12))
            x[:3] = x[:3] * gain + bias

            # 4. Mild Amplitude/Intensity log-gain jitter (~+-15% reflectance shift)
            if self.channels == 4:
                amp_shift = np.float32(random.uniform(-0.03, 0.03))
                x[3] = np.clip(x[3] + amp_shift, -1.0, 1.0)
            elif self.channels >= 5:
                amp_shift = np.float32(random.uniform(-0.03, 0.03))
                x[4] = np.clip(x[4] + amp_shift, -1.0, 1.0)
            if self.channels == 6:
                int_shift = np.float32(random.uniform(-0.03, 0.03))
                x[5] = np.clip(x[5] + int_shift, -1.0, 1.0)

        return torch.from_numpy(x), label


def build_mobilenet_v2(channels: int = 5, pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        model = mobilenet_v2(weights=weights)
    except Exception as exc:
        print(f"[WARN] Could not load ImageNet weights ({exc}); falling back to random init.")
        model = mobilenet_v2(weights=None)
        pretrained = False

    old_conv = model.features[0][0]
    if channels != 3:
        new_conv = nn.Conv2d(
            in_channels=channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            if pretrained:
                new_conv.weight[:, :3] = old_conv.weight
                mean_w = old_conv.weight.mean(dim=1, keepdim=True) * 0.5
                new_conv.weight[:, 3:] = mean_w.repeat(1, channels - 3, 1, 1)
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
        model.features[0][0] = new_conv

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.last_channel, len(CLASS_NAMES)),
    )
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    tp = fp = tn = fn = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * y.size(0)
        preds = logits.argmax(dim=1)
        total += y.size(0)
        tp += int(((preds == 1) & (y == 1)).sum().item())
        tn += int(((preds == 0) & (y == 0)).sum().item())
        fp += int(((preds == 1) & (y == 0)).sum().item())
        fn += int(((preds == 0) & (y == 1)).sum().item())

    acc = (tp + tn) / max(total, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {
        "loss": total_loss / max(total, 1),
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def export_onnx(model: nn.Module, onnx_path: Path, channels: int, hw: Tuple[int, int]):
    model.eval().cpu()
    dummy = torch.randn(1, channels, hw[0], hw[1], dtype=torch.float32)
    # Prefer legacy TorchScript ONNX exporter (opset 10) so Clip(ReLU6) uses 1 input
    # and loads identically in BOTH onnxruntime AND Ubuntu OpenCV 4.6 cv2.dnn!
    try:
        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=10,
            do_constant_folding=True,
            dynamo=False,
        )
    except Exception as exc:
        print(f"[WARN] Legacy opset-13 export failed ({exc}); retrying with opset 18 dynamo exporter.")
        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=18,
            dynamo=True,
            external_data=False,
        )


def main():
    parser = argparse.ArgumentParser(description="Train 3ch/5ch/6ch MobileNetV2 water classifier.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_DIR, help="Dataset dir with no_water/ and water/")
    parser.add_argument("--channels", type=int, default=5, choices=[3, 4, 5, 6], help="Input channels (3=RGB, 4=RGB+Amp, 5=RGB+D+A, 6=RGB+D+A+I)")
    parser.add_argument("--amp-mode", default="raw", choices=list(AMP_MODES), help="Amplitude preprocessing (default: raw)")
    parser.add_argument("--depth-mode", default="raw", choices=list(DEPTH_MODES), help="Depth preprocessing (default: raw)")
    parser.add_argument("--floor-lut", type=Path, default=DEFAULT_FLOOR_LUT, help="Floor LUT (used for residual depth / dist3 amp)")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs (default: 20)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Head learning rate (backbone uses 0.2x)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet transfer learning")
    parser.add_argument("--out", type=Path, default=None, help="Output run dir (default: runs/exp_<C>ch_<amp>_<dep>)")
    args = parser.parse_args()

    set_seed(args.seed)
    samples = discover_samples(args.data)
    if len(samples) < 4:
        raise SystemExit(
            f"Not enough samples in {args.data} (found {len(samples)}). "
            f"Collect at least a few samples in both no_water/ and water/ first."
        )

    n0 = sum(1 for _, y in samples if y == 0)
    n1 = sum(1 for _, y in samples if y == 1)
    if n0 < 2 or n1 < 2:
        raise SystemExit(f"Need at least 2 samples per class (no_water={n0}, water={n1}).")

    # Inspect spatial shape from first sample
    first_d = np.load(samples[0][0], allow_pickle=True)
    h, w = first_d["depth_aligned"].shape[:2]

    train_items, val_items = stratified_split(samples, args.val_ratio, args.seed)
    train_ds = WaterNpzDataset(
        train_items, channels=args.channels, amp_mode=args.amp_mode,
        depth_mode=args.depth_mode, lut_path=args.floor_lut, augment=True,
    )
    val_ds = WaterNpzDataset(
        val_items, channels=args.channels, amp_mode=args.amp_mode,
        depth_mode=args.depth_mode, lut_path=args.floor_lut, augment=False,
    )
    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False, num_workers=0)

    default_name = f"exp_{args.channels}ch" if (args.amp_mode == "raw" and args.depth_mode == "raw") else f"exp_{args.channels}ch_a-{args.amp_mode}_d-{args.depth_mode}"
    out_dir = args.out or (REPO_DIR / "runs" / default_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mobilenet_v2(channels=args.channels, pretrained=not args.no_pretrained).to(device)

    # Class weights handle imbalance if one class has fewer samples
    w0 = len(train_items) / max(2.0 * sum(1 for _, y in train_items if y == 0), 1.0)
    w1 = len(train_items) / max(2.0 * sum(1 for _, y in train_items if y == 1), 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([w0, w1], dtype=torch.float32, device=device))

    # Differential LR: faster adaptation for new first conv + classifier head, gentle fine-tune for backbone
    head_params = list(model.features[0][0].parameters()) + list(model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": body_params, "lr": args.lr * 0.2},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    print(
        f"[TRAIN] channels={args.channels} (amp={args.amp_mode}, depth={args.depth_mode}) | "
        f"input={w}x{h} | device={device} | pretrained={not args.no_pretrained} | "
        f"total={len(samples)} (no_water={n0}, water={n1}) | split={len(train_items)}/{len(val_items)}"
    )

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    best_pt = out_dir / f"best_{args.channels}ch.pt"
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * y.size(0)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += y.size(0)
        scheduler.step()

        val_m = evaluate(model, val_loader, device)
        tr_acc = tr_correct / max(tr_total, 1)
        score = val_m["f1"] + 0.01 * val_m["acc"] - 0.001 * val_m["loss"]
        mark = ""
        if score > best_score:
            best_score = score
            best_metrics = dict(val_m)
            best_metrics["best_epoch"] = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "channels": args.channels,
                    "input_hw": [h, w],
                    "class_names": list(CLASS_NAMES),
                    "val_metrics": best_metrics,
                },
                best_pt,
            )
            mark = " *BEST*"
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"tr_loss={tr_loss/max(tr_total,1):.4f} tr_acc={tr_acc*100:5.1f}% | "
            f"val_loss={val_m['loss']:.4f} val_acc={val_m['acc']*100:5.1f}% val_f1={val_m['f1']*100:5.1f}% "
            f"(TP={val_m['tp']} TN={val_m['tn']} FP={val_m['fp']} FN={val_m['fn']}){mark}"
        )

    elapsed = time.perf_counter() - t_start
    # Reload best weights and export ONNX
    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    onnx_path = out_dir / f"best_{args.channels}ch.onnx"
    export_onnx(model, onnx_path, args.channels, (h, w))

    summary = {
        "channels": args.channels,
        "amp_mode": args.amp_mode,
        "depth_mode": args.depth_mode,
        "input_hw": [h, w],
        "class_names": list(CLASS_NAMES),
        "pretrained": not args.no_pretrained,
        "total_samples": len(samples),
        "class_counts": {"no_water": n0, "water": n1},
        "train_samples": len(train_items),
        "val_samples": len(val_items),
        "epochs": args.epochs,
        "elapsed_sec": round(elapsed, 2),
        "best_val": best_metrics,
        "onnx_path": str(onnx_path),
        "pt_path": str(best_pt),
    }
    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[DONE] {elapsed:.1f}s | Best Epoch {best_metrics.get('best_epoch')}: "
        f"val_acc={best_metrics.get('acc', 0)*100:.1f}%, val_f1={best_metrics.get('f1', 0)*100:.1f}%"
    )
    print(f"       ONNX saved -> {onnx_path}")
    print(f"       Meta saved -> {summary_path}")


if __name__ == "__main__":
    main()
