"""Self-contained GPU training script for StegoProof detectors on an ALASKA2 subset (v2).

Usage on Kaggle:
1. Attach the ALASKA2 Image Steganalysis dataset to your Kaggle notebook.
2. Enable GPU accelerator (T4 or P100). For ARCH=effnet_b0 with PRETRAINED=1, also switch
   Internet ON in the notebook settings (needed once, to download the ImageNet weights).
3. Run this script; download `stegonet_best.pt` and the `*_scores.csv` files
   from `/kaggle/working/stegoproof_artifacts/` into your local `models/production` folder.

Local CPU smoke test (no dataset, no internet, about a minute):
    python scripts/train_stegonet_kaggle.py --smoke-test

What changed from v1 (see README comments next to each setting):
  * ARCH: "effnet_b0" (ImageNet-pretrained EfficientNet-B0, default) or "srm" (the original
    SRM + CNN, kept so older checkpoints stay reproducible).
  * Random 8-pixel-aligned crops for training (keeps the JPEG block grid), aligned centre
    crop for evaluation. No resizing of 512x512 images.
  * OneCycle learning-rate schedule, mixed precision on GPU, gradient clipping.
  * Early stop when the model shows no sign of learning (saves GPU quota).
  * Same leakage-free grouped split and the same output files as v1.
"""

import csv
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

# -----------------------------
# Configuration (override with environment variables)
# -----------------------------
ALASKA2_ROOT = os.environ.get("ALASKA2_ROOT", "/kaggle/input/alaska2-image-steganalysis")
OUTPUT_DIR = Path(os.environ.get("STEGOPROOF_OUT", "/kaggle/working/stegoproof_artifacts"))
ARCH = os.environ.get("ARCH", "effnet_b0")  # "effnet_b0" or "srm"
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"  # only used by effnet_b0
MAX_BASE_IDS = int(os.environ.get("MAX_BASE_IDS", "8000"))  # x4 classes = 32,000 images
IMAGE_SIZE = 256
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
EPOCHS = int(os.environ.get("EPOCHS", "10"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "3e-4" if ARCH == "effnet_b0" else "1e-3"))
WEIGHT_DECAY = 1e-4
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "4"))
USE_AMP = os.environ.get("AMP", "1") == "1"  # mixed precision, GPU only
# Early stop: if best validation AUC is still below ABORT_MIN_AUC after ABORT_AFTER_EPOCH
# epochs, stop instead of burning quota. Set ABORT_MIN_AUC=0 to disable.
ABORT_AFTER_EPOCH = int(os.environ.get("ABORT_AFTER_EPOCH", "3"))
ABORT_MIN_AUC = float(os.environ.get("ABORT_MIN_AUC", "0.55"))
SEED = 42
CLASSES = ("Cover", "JMiPOD", "JUNIWARD", "UERD")
JPEG_BLOCK = 8


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# 1. Leakage-Free Grouped Split (unchanged from v1)
# -----------------------------
def build_grouped_splits(
    dataset_root: Path,
    max_ids: Optional[int] = MAX_BASE_IDS,
    seed: int = SEED,
) -> Dict[str, List[Dict[str, str]]]:
    cover_dir = dataset_root / "Cover"
    if not cover_dir.is_dir():
        raise FileNotFoundError(f"Cover directory not found at {cover_dir}")

    stego_dirs = [dataset_root / c for c in CLASSES[1:] if (dataset_root / c).is_dir()]
    if not stego_dirs:
        raise FileNotFoundError(f"No stego directories found under {dataset_root}")

    valid_ids = sorted(
        p.name
        for p in cover_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and any((sd / p.name).is_file() for sd in stego_dirs)
    )

    rng = random.Random(seed)
    rng.shuffle(valid_ids)
    if max_ids is not None and max_ids > 0:
        valid_ids = valid_ids[:max_ids]

    n = len(valid_ids)
    n_train = int(round(n * 0.60))
    n_cal = int(round(n * 0.15))
    n_val = int(round(n * 0.10))

    id_splits = {
        "train": valid_ids[:n_train],
        "calibration": valid_ids[n_train : n_train + n_cal],
        "validation": valid_ids[n_train + n_cal : n_train + n_cal + n_val],
        "test": valid_ids[n_train + n_cal + n_val :],
    }

    # Verify zero ID overlap
    seen = set()
    for split_name, ids in id_splits.items():
        assert len(seen.intersection(ids)) == 0, f"Leakage detected in {split_name}"
        seen.update(ids)

    avail_classes = [c for c in CLASSES if (dataset_root / c).is_dir()]
    records: Dict[str, List[Dict[str, str]]] = {k: [] for k in id_splits}
    for split_name, ids in id_splits.items():
        for img_id in ids:
            for cls_name in avail_classes:
                fpath = dataset_root / cls_name / img_id
                if fpath.is_file():
                    records[split_name].append(
                        {
                            "image_id": img_id,
                            "split": split_name,
                            "algorithm": cls_name,
                            "label": "0" if cls_name == "Cover" else "1",
                            "path": str(fpath),
                        }
                    )
    return records


# -----------------------------
# 2. Stego-Safe Dataset Loader
# -----------------------------
def crop_offsets(w: int, h: int, size: int, random_crop: bool, rng: random.Random) -> Tuple[int, int]:
    """Top-left crop offsets that stay aligned to the 8x8 JPEG block grid.

    Training uses a random aligned offset; evaluation uses the aligned centre. Alignment
    matters because ALASKA2 embeds in JPEG DCT blocks: an unaligned crop shifts the block grid
    and hides exactly the periodic structure the detector should learn from.
    """
    max_left = max(0, w - size)
    max_top = max(0, h - size)
    if random_crop:
        left = rng.randrange(0, max_left // JPEG_BLOCK + 1) * JPEG_BLOCK
        top = rng.randrange(0, max_top // JPEG_BLOCK + 1) * JPEG_BLOCK
    else:
        left = (max_left // 2) // JPEG_BLOCK * JPEG_BLOCK
        top = (max_top // 2) // JPEG_BLOCK * JPEG_BLOCK
    return left, top


class Alaska2StegoDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], image_size: int = 256, augment: bool = False) -> None:
        self.rows = rows
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        row = self.rows[idx]
        with Image.open(row["path"]) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w >= self.image_size and h >= self.image_size:
                left, top = crop_offsets(w, h, self.image_size, self.augment, random)
                rgb = rgb.crop((left, top, left + self.image_size, top + self.image_size))
            else:
                rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)

            arr = np.asarray(rgb, dtype=np.float32) / 255.0

        # Lossless dihedral augmentations only (preserves steganalysis residual noise)
        if self.augment:
            if random.random() < 0.5:
                arr = np.fliplr(arr).copy()
            if random.random() < 0.5:
                arr = np.flipud(arr).copy()
            k_rot = random.randint(0, 3)
            if k_rot > 0:
                arr = np.rot90(arr, k=k_rot).copy()

        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return tensor, label, row["image_id"], row["algorithm"]


# -----------------------------
# 3. Model architectures
# -----------------------------
def _build_srm_kernels() -> torch.Tensor:
    kv = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    ) / 12.0
    sq3 = np.zeros((5, 5), dtype=np.float32)
    sq3[1:4, 1:4] = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4.0
    h2 = np.zeros((5, 5), dtype=np.float32)
    h2[2, 1:4] = np.array([-1.0, 2.0, -1.0], dtype=np.float32) / 2.0
    v2 = np.zeros((5, 5), dtype=np.float32)
    v2[1:4, 2] = np.array([-1.0, 2.0, -1.0], dtype=np.float32) / 2.0
    d1 = np.zeros((5, 5), dtype=np.float32)
    d1[1, 1], d1[2, 2], d1[3, 3] = -0.5, 1.0, -0.5
    d2 = np.zeros((5, 5), dtype=np.float32)
    d2[1, 3], d2[2, 2], d2[3, 1] = -0.5, 1.0, -0.5

    weight = np.zeros((18, 3, 5, 5), dtype=np.float32)
    for k_idx, kernel in enumerate([kv, sq3, h2, v2, d1, d2]):
        for ch in range(3):
            weight[k_idx * 3 + ch, ch, :, :] = kernel
    return torch.from_numpy(weight)


class SRMFilterBank(nn.Module):
    def __init__(self, truncate_threshold: float = 3.0) -> None:
        super().__init__()
        self.register_buffer("weight", _build_srm_kernels())
        self.truncate_threshold = float(truncate_threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residuals = F.conv2d(x, self.weight, bias=None, stride=1, padding=2)
        return torch.clamp(residuals, -self.truncate_threshold, self.truncate_threshold)


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool: bool = True) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StegoNet(nn.Module):
    """Original v1 architecture (SRM filter bank + small CNN). Kept for reproducibility."""

    def __init__(self, dropout: float = 0.25) -> None:
        super().__init__()
        self.srm = SRMFilterBank(truncate_threshold=3.0)
        self.features = nn.Sequential(
            ConvBlock(18, 32, pool=False),
            ConvBlock(32, 32, pool=True),
            ConvBlock(32, 64, pool=True),
            ConvBlock(64, 128, pool=True),
            ConvBlock(128, 256, pool=True),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.max() <= 1.0:
            x = x * 255.0
        h = self.srm(x)
        h = self.features(h)
        h = self.gap(h)
        return self.classifier(h).squeeze(-1)


class EffNetStego(nn.Module):
    """EfficientNet-B0 (optionally ImageNet-pretrained) with a one-logit head.

    Input is an RGB tensor in [0, 1]; ImageNet mean/std normalisation is applied inside
    forward(), so callers (training, evaluation, the Streamlit app) all feed the same range.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            backbone = efficientnet_b0(weights=weights)
        except Exception as exc:  # noqa: BLE001 - surface a clear, actionable message
            raise RuntimeError(
                "Could not load the ImageNet weights for EfficientNet-B0 "
                f"({exc}). On Kaggle, switch Internet ON in the notebook settings, "
                "or run with PRETRAINED=0 to train from scratch."
            ) from exc
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.backbone(x).squeeze(-1)


def build_model(arch: str, pretrained: bool) -> nn.Module:
    if arch == "effnet_b0":
        return EffNetStego(pretrained=pretrained, dropout=0.25)
    if arch == "srm":
        return StegoNet(dropout=0.25)
    raise ValueError(f"Unknown ARCH '{arch}'. Use 'effnet_b0' or 'srm'.")


ARCH_LABELS = {"effnet_b0": "StegoNet-EffNetB0", "srm": "StegoNet-SRM"}


# -----------------------------
# 4. Evaluation & Score Export
# -----------------------------
@torch.inference_mode()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, List[Dict[str, object]]]:
    model.eval()
    all_labels: List[float] = []
    all_logits: List[float] = []
    rows_out: List[Dict[str, object]] = []

    for x, y, img_ids, algos in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x).float().cpu().numpy().tolist()
        labels = y.numpy().tolist()

        all_logits.extend(logits)
        all_labels.extend(labels)
        for img_id, algo, lbl, lgt in zip(img_ids, algos, labels, logits):
            rows_out.append(
                {
                    "image_id": img_id,
                    "algorithm": algo,
                    "label": int(lbl),
                    "raw_logit": round(float(lgt), 6),
                }
            )

    auc = float(roc_auc_score(all_labels, all_logits)) if len(set(all_labels)) > 1 else 0.5
    return auc, rows_out


def save_score_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "algorithm", "label", "raw_logit"])
        writer.writeheader()
        writer.writerows(rows)


# -----------------------------
# 5. Smoke-test dataset (random JPEGs; checks the code path only, not learning)
# -----------------------------
def make_smoke_dataset(root: Path, n_ids: int = 10) -> None:
    rng = np.random.default_rng(0)
    for cls in CLASSES:
        (root / cls).mkdir(parents=True, exist_ok=True)
    for i in range(n_ids):
        base = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        for cls in CLASSES:
            arr = base if cls == "Cover" else np.clip(base.astype(int) + rng.integers(-1, 2, base.shape), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(root / cls / f"{i:05d}.jpg", format="JPEG", quality=90)


def main(smoke_test: bool = False) -> None:
    cfg = {
        "root": Path(ALASKA2_ROOT),
        "out": OUTPUT_DIR,
        "arch": ARCH,
        "pretrained": PRETRAINED,
        "max_ids": MAX_BASE_IDS,
        "epochs": EPOCHS,
        "batch": BATCH_SIZE,
        "workers": NUM_WORKERS,
        "abort_min_auc": ABORT_MIN_AUC,
    }
    tmp_ctx = None
    if smoke_test:
        tmp_ctx = tempfile.TemporaryDirectory()
        tmp = Path(tmp_ctx.name)
        make_smoke_dataset(tmp / "alaska2", n_ids=10)
        cfg.update(
            root=tmp / "alaska2",
            out=tmp / "out",
            pretrained=False,  # no internet needed
            max_ids=10,
            epochs=1,
            batch=4,
            workers=0,
            abort_min_auc=0.0,
        )
        print("SMOKE TEST: random data, CPU-friendly. This checks the code runs, not that it learns.")

    seed_everything(SEED)
    cfg["out"].mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = USE_AMP and device.type == "cuda"
    print(f"Running {ARCH_LABELS[cfg['arch']]} training on device: {device} (mixed precision: {use_amp})")

    splits = build_grouped_splits(cfg["root"], max_ids=cfg["max_ids"], seed=SEED)
    for k, v in splits.items():
        print(f"Split '{k}': {len(v)} images ({len(v) // 4} base IDs)")

    def make_loader(split: str, train: bool) -> DataLoader:
        return DataLoader(
            Alaska2StegoDataset(splits[split], image_size=IMAGE_SIZE, augment=train),
            batch_size=cfg["batch"],
            shuffle=train,
            drop_last=train,  # BatchNorm needs batches larger than 1
            num_workers=cfg["workers"],
            pin_memory=device.type == "cuda",
        )

    train_loader = make_loader("train", True)
    cal_loader = make_loader("calibration", False)
    val_loader = make_loader("validation", False)
    test_loader = make_loader("test", False)

    model = build_model(cfg["arch"], cfg["pretrained"]).to(device)
    # Cover vs 3 stego classes has 1:3 ratio; weight positive class by 1/3 for balanced prior
    pos_weight = torch.tensor([1.0 / 3.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        total_steps=cfg["epochs"] * max(1, len(train_loader)),
        pct_start=0.15,
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_auc = -1.0
    best_ckpt_path = cfg["out"] / "stegonet_best.pt"
    aborted = False

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        t0 = time.time()
        for x, y, _, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            running_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)

        train_loss = running_loss / max(1, seen)
        val_auc, _ = evaluate_split(model, val_loader, device)
        print(
            f"Epoch {epoch:02d}/{cfg['epochs']:02d} | Train Loss: {train_loss:.4f} | "
            f"Val ROC-AUC: {val_auc:.4f} | {time.time() - t0:.0f}s"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_arch": ARCH_LABELS[cfg["arch"]],
                    "arch_key": cfg["arch"],
                    "pretrained_init": bool(cfg["pretrained"]) if cfg["arch"] == "effnet_b0" else False,
                    "image_size": IMAGE_SIZE,
                    "max_base_ids": cfg["max_ids"],
                    "seed": SEED,
                    "best_val_auc": round(best_val_auc, 6),
                },
                best_ckpt_path,
            )

        if cfg["abort_min_auc"] > 0 and epoch >= ABORT_AFTER_EPOCH and best_val_auc < cfg["abort_min_auc"]:
            print(
                f"STOPPING EARLY: best validation AUC {best_val_auc:.4f} is still below "
                f"{cfg['abort_min_auc']:.2f} after {epoch} epochs, so the model is not learning. "
                "Not spending more GPU quota. (Set ABORT_MIN_AUC=0 to disable this check.)"
            )
            aborted = True
            break

    if aborted:
        meta = {
            "arch": cfg["arch"],
            "aborted_no_learning": True,
            "best_validation_auc": round(best_val_auc, 6),
            "epochs_run": epoch,
            "max_base_ids": cfg["max_ids"],
        }
        (cfg["out"] / "training_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("Training aborted. Summary:", json.dumps(meta))
        return

    # Load best checkpoint and export raw logits for calibration, validation, and test splits
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    cal_auc, cal_rows = evaluate_split(model, cal_loader, device)
    val_auc, val_rows = evaluate_split(model, val_loader, device)
    test_auc, test_rows = evaluate_split(model, test_loader, device)

    save_score_csv(cfg["out"] / "calibration_scores.csv", cal_rows)
    save_score_csv(cfg["out"] / "validation_scores.csv", val_rows)
    save_score_csv(cfg["out"] / "test_scores.csv", test_rows)

    meta = {
        "arch": cfg["arch"],
        "pretrained_init": bool(cfg["pretrained"]) if cfg["arch"] == "effnet_b0" else False,
        "max_base_ids": cfg["max_ids"],
        "epochs": cfg["epochs"],
        "calibration_auc": round(cal_auc, 6),
        "validation_auc": round(val_auc, 6),
        "test_auc": round(test_auc, 6),
    }
    (cfg["out"] / "training_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Training complete! Summary:", json.dumps(meta))

    if smoke_test:
        produced = sorted(p.name for p in cfg["out"].iterdir())
        print("SMOKE TEST PASSED. Files produced:", ", ".join(produced))
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main(smoke_test="--smoke-test" in sys.argv)