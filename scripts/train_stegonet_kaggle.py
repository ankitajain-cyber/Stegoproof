"""Self-contained Kaggle GPU training script for StegoNet on an ALASKA2 subset.

Usage on Kaggle:
1. Attach the ALASKA2 Image Steganalysis dataset to your Kaggle notebook.
2. Enable GPU accelerator (T4 x2 or P100).
3. Run this script; download `stegonet_best.pt` and the `*_scores.csv` files
   from `/kaggle/working/stegoproof_artifacts/` into your local `models/` folder.
"""

import csv
import json
import os
import random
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
# Configuration (adjust as needed)
# -----------------------------
ALASKA2_ROOT = os.environ.get("ALASKA2_ROOT", "/kaggle/input/alaska2-image-steganalysis")
OUTPUT_DIR = Path(os.environ.get("STEGOPROOF_OUT", "/kaggle/working/stegoproof_artifacts"))
MAX_BASE_IDS = int(os.environ.get("MAX_BASE_IDS", "3000"))  # 3000 IDs x 4 classes = 12,000 images
IMAGE_SIZE = 256
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42
CLASSES = ("Cover", "JMiPOD", "JUNIWARD", "UERD")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# 1. Leakage-Free Grouped Split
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
                left = (w - self.image_size) // 2
                top = (h - self.image_size) // 2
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
# 3. Model Architecture (Matches src/stegoproof/detector.py)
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
        logits = model(x).cpu().numpy().tolist()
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


def main() -> None:
    seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running StegoNet training on device: {device}")

    dataset_root = Path(ALASKA2_ROOT)
    splits = build_grouped_splits(dataset_root, max_ids=MAX_BASE_IDS, seed=SEED)
    for k, v in splits.items():
        print(f"Split '{k}': {len(v)} images ({len(v) // 4} base IDs)")

    train_loader = DataLoader(
        Alaska2StegoDataset(splits["train"], image_size=IMAGE_SIZE, augment=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    cal_loader = DataLoader(
        Alaska2StegoDataset(splits["calibration"], image_size=IMAGE_SIZE, augment=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        Alaska2StegoDataset(splits["validation"], image_size=IMAGE_SIZE, augment=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = DataLoader(
        Alaska2StegoDataset(splits["test"], image_size=IMAGE_SIZE, augment=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = StegoNet(dropout=0.25).to(device)
    # Cover vs 3 stego classes has 1:3 ratio; weight positive class by 1/3 for balanced prior
    pos_weight = torch.tensor([1.0 / 3.0], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_auc = -1.0
    best_ckpt_path = OUTPUT_DIR / "stegonet_best.pt"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for x, y, _, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, len(splits["train"]))
        val_auc, _ = evaluate_split(model, val_loader, device)
        print(f"Epoch {epoch:02d}/{EPOCHS:02d} | Train Loss: {train_loss:.4f} | Val ROC-AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_arch": "StegoNet-SRM",
                    "image_size": IMAGE_SIZE,
                    "max_base_ids": MAX_BASE_IDS,
                    "seed": SEED,
                    "best_val_auc": round(best_val_auc, 6),
                },
                best_ckpt_path,
            )

    # Load best checkpoint and export raw logits for calibration, validation, and test splits
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    cal_auc, cal_rows = evaluate_split(model, cal_loader, device)
    val_auc, val_rows = evaluate_split(model, val_loader, device)
    test_auc, test_rows = evaluate_split(model, test_loader, device)

    save_score_csv(OUTPUT_DIR / "calibration_scores.csv", cal_rows)
    save_score_csv(OUTPUT_DIR / "validation_scores.csv", val_rows)
    save_score_csv(OUTPUT_DIR / "test_scores.csv", test_rows)

    meta = {
        "max_base_ids": MAX_BASE_IDS,
        "epochs": EPOCHS,
        "calibration_auc": round(cal_auc, 6),
        "validation_auc": round(val_auc, 6),
        "test_auc": round(test_auc, 6),
    }
    (OUTPUT_DIR / "training_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Training complete! Summary:", json.dumps(meta))


if __name__ == "__main__":
    main()
