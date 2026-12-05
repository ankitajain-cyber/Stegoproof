"""Fit ForensicLRCalibrator on Kaggle score CSVs, render Tippett plot, and audit test metrics.

Usage:
  python scripts/fit_calibrator.py --artifacts-dir models/production
  # Optional: include --dataset-root <path_to_alaska2_subset> to also run recompression robustness benchmark
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stegoproof.calibrator import (
    ForensicLRCalibrator,
    compute_cllr,
    compute_cllr_min_pav,
    compute_ece,
    compute_eer,
    load_scores_csv,
    render_tippett_plot_bytes,
)
from stegoproof.detector import StegoDetector
from stegoproof.robustness import evaluate_robustness_tiers


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit StegoProof LR calibrator and generate forensic diagnostics.")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ROOT_DIR / "models" / "production",
        help="Directory containing stegonet_best.pt, calibration_scores.csv, validation_scores.csv, and test_scores.csv",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional local ALASKA2 dataset root to run simulated recompression robustness benchmark on test_scores.csv",
    )
    parser.add_argument(
        "--max-robustness-samples",
        type=int,
        default=200,
        help="Maximum test samples to evaluate per recompression tier when --dataset-root is provided",
    )
    args = parser.parse_args()

    art_dir: Path = args.artifacts_dir
    cal_csv = art_dir / "calibration_scores.csv"
    val_csv = art_dir / "validation_scores.csv"
    test_csv = art_dir / "test_scores.csv"
    ckpt_path = art_dir / "stegonet_best.pt"

    for req in (cal_csv, val_csv):
        if not req.is_file():
            raise FileNotFoundError(f"Required score file missing: {req}")

    cal_x, cal_y = load_scores_csv(cal_csv)
    val_x, val_y = load_scores_csv(val_csv)

    calibrator = ForensicLRCalibrator()
    val_metrics = calibrator.fit(cal_x, cal_y, val_x, val_y)
    cal_json_path = calibrator.save(art_dir / "calibrator.json")

    # Render validation Tippett plot
    val_log10_lr = calibrator.transform_log_lr(val_x) / np.log(10.0)
    val_tippett = render_tippett_plot_bytes(
        val_log10_lr[val_y == 1],
        val_log10_lr[val_y == 0],
        title="Validation Tippett Plot — StegoProof Calibrated LR",
    )
    (art_dir / "validation_tippett.png").write_bytes(val_tippett)

    summary = {
        "calibrator_json": str(cal_json_path),
        "validation_metrics": val_metrics,
    }

    if test_csv.is_file():
        test_x, test_y = load_scores_csv(test_csv)
        test_ln_lr = calibrator.transform_log_lr(test_x)
        test_probs = 1.0 / (1.0 + np.exp(-test_ln_lr))

        test_cllr = compute_cllr(test_ln_lr, test_y)
        test_cllr_min = compute_cllr_min_pav(test_x, test_y)
        test_cllr_cal = max(0.0, test_cllr - test_cllr_min)
        test_ece = compute_ece(test_probs, test_y, n_bins=10)
        test_eer = compute_eer(test_ln_lr, test_y)
        test_auc = float(roc_auc_score(test_y, test_x)) if len(set(test_y)) > 1 else 0.5

        test_log10_lr = test_ln_lr / np.log(10.0)
        test_tippett = render_tippett_plot_bytes(
            test_log10_lr[test_y == 1],
            test_log10_lr[test_y == 0],
            title="Held-Out Test Tippett Plot — StegoProof Calibrated LR",
        )
        (art_dir / "test_tippett.png").write_bytes(test_tippett)

        summary["test_metrics"] = {
            "roc_auc": round(test_auc, 6),
            "eer": round(test_eer, 6),
            "cllr": round(test_cllr, 6),
            "cllr_min": round(test_cllr_min, 6),
            "cllr_cal": round(test_cllr_cal, 6),
            "ece": round(test_ece, 6),
        }

        if args.dataset_root is not None and ckpt_path.is_file():
            detector = StegoDetector(checkpoint_path=ckpt_path)
            rob_report = evaluate_robustness_tiers(
                test_csv_path=test_csv,
                dataset_root=args.dataset_root,
                detector=detector,
                calibrator=calibrator,
                max_samples=args.max_robustness_samples,
            )
            (art_dir / "robustness_report.json").write_text(
                json.dumps(rob_report, indent=2),
                encoding="utf-8",
            )
            summary["robustness_tiers"] = rob_report["tiers"]

    report_path = art_dir / "calibration_audit.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
