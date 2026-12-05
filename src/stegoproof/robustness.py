"""Simulated social-app recompression pipelines and forensic LR calibration degradation evaluator."""

import csv
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from stegoproof.calibrator import (
    ForensicLRCalibrator,
    compute_cllr,
    compute_cllr_min_pav,
    compute_ece,
    compute_eer,
)
from stegoproof.detector import StegoDetector

RECOMPRESSION_TIERS: Dict[str, Dict[str, Any]] = {
    "clean_original": {
        "label": "Unmodified Exhibit (Clean / Native)",
        "jpeg_quality": None,
        "max_long_edge": None,
        "description": "Original bit-exact input bytes without secondary recompression.",
    },
    "social_light_qf85": {
        "label": "Simulated Light Recompression (JPEG QF 85, Native Size)",
        "jpeg_quality": 85,
        "max_long_edge": None,
        "description": "Simulated high-quality messaging upload (EXIF stripped, JPEG QF 85).",
    },
    "social_standard_qf75_1600px": {
        "label": "Simulated Standard Social App (Max 1600px, JPEG QF 75)",
        "jpeg_quality": 75,
        "max_long_edge": 1600,
        "description": "Simulated WhatsApp/Telegram standard-mode pipeline (downscale <=1600px + JPEG QF 75).",
    },
    "social_heavy_qf65_1280px": {
        "label": "Simulated Heavy Recompression (Max 1280px, JPEG QF 65)",
        "jpeg_quality": 65,
        "max_long_edge": 1280,
        "description": "Simulated aggressive bandwidth-saver recompression (downscale <=1280px + JPEG QF 65).",
    },
}


def simulate_recompression_bytes(
    image_bytes: bytes,
    jpeg_quality: Optional[int] = 75,
    max_long_edge: Optional[int] = 1600,
) -> bytes:
    """Apply simulated social-platform resize and JPEG recompression in memory."""
    if jpeg_quality is None and max_long_edge is None:
        return image_bytes

    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if max_long_edge is not None and max(w, h) > max_long_edge:
            scale = max_long_edge / float(max(w, h))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)

        buf = BytesIO()
        q = int(jpeg_quality) if jpeg_quality is not None else 95
        # Saving without EXIF mimics metadata stripping by social messaging platforms
        rgb.save(buf, format="JPEG", quality=q, subsampling=2)
        return buf.getvalue()


def evaluate_robustness_tiers(
    test_csv_path: Union[str, Path],
    dataset_root: Union[str, Path],
    detector: StegoDetector,
    calibrator: ForensicLRCalibrator,
    tiers: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Benchmark detector AUC/EER and LR calibration metrics (Cllr, Cllr_cal, ECE) across compression tiers."""
    if not detector.checkpoint_loaded:
        raise RuntimeError("StegoDetector must load a trained checkpoint before robustness evaluation.")
    if not calibrator.fitted:
        raise RuntimeError("ForensicLRCalibrator must be fitted before robustness evaluation.")

    root = Path(dataset_root)
    rows: List[Dict[str, str]] = []
    with Path(test_csv_path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    if max_samples is not None and max_samples > 0:
        rows = rows[:max_samples]

    selected_tiers = tiers or list(RECOMPRESSION_TIERS.keys())
    tier_results: Dict[str, Any] = {}

    for tier_key in selected_tiers:
        if tier_key not in RECOMPRESSION_TIERS:
            raise ValueError(f"Unknown recompression tier '{tier_key}'. Valid: {list(RECOMPRESSION_TIERS.keys())}")

        cfg = RECOMPRESSION_TIERS[tier_key]
        logits: List[float] = []
        labels: List[int] = []

        for row in rows:
            rel = row.get("rel_path") or f"{row['algorithm']}/{row['image_id']}"
            img_path = root / rel
            raw_bytes = img_path.read_bytes()
            degraded_bytes = simulate_recompression_bytes(
                raw_bytes,
                jpeg_quality=cfg["jpeg_quality"],
                max_long_edge=cfg["max_long_edge"],
            )
            pred = detector.predict_logit_from_bytes(degraded_bytes)
            logits.append(float(pred["raw_logit"]))
            labels.append(int(row["label"]))

        logits_arr = np.asarray(logits, dtype=np.float64)
        labels_arr = np.asarray(labels, dtype=np.int64)

        log_lr = calibrator.transform_log_lr(logits_arr)
        probs = 1.0 / (1.0 + np.exp(-log_lr))

        auc = float(roc_auc_score(labels_arr, logits_arr)) if len(set(labels_arr)) > 1 else 0.5
        eer = compute_eer(log_lr, labels_arr)
        cllr = compute_cllr(log_lr, labels_arr)
        cllr_min = compute_cllr_min_pav(logits_arr, labels_arr)
        cllr_cal = max(0.0, cllr - cllr_min)
        ece = compute_ece(probs, labels_arr, n_bins=10)

        reliable = (
            not np.isnan(cllr)
            and cllr < calibrator.max_cllr
            and cllr_cal < calibrator.max_cllr_cal
            and ece < calibrator.max_ece
        )

        tier_results[tier_key] = {
            "label": cfg["label"],
            "jpeg_quality": cfg["jpeg_quality"],
            "max_long_edge": cfg["max_long_edge"],
            "samples_evaluated": len(labels_arr),
            "roc_auc": round(auc, 4),
            "eer": round(eer, 4),
            "cllr": round(cllr, 4),
            "cllr_min": round(cllr_min, 4),
            "cllr_cal": round(cllr_cal, 4),
            "ece": round(ece, 4),
            "calibration_status": "Calibrated LR Valid" if reliable else "LR not reliable",
        }

    return {
        "methodological_note": (
            "Evaluated using simulated JPEG recompression and bilinear resizing tiers; "
            "proprietary real-world social-app pipelines may differ in chroma subsampling and quantization."
        ),
        "tiers": tier_results,
    }
