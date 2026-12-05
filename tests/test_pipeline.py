"""End-to-end unit and integration tests for StegoProof Phase 1-5 modules."""

import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stegoproof import (
    ForensicLRCalibrator,
    StegoDetector,
    StegoNet,
    analyze_jpeg_bytes,
    build_alaska2_splits,
    build_support_pdf_bytes,
    evaluate_robustness_tiers,
    extract_metadata_from_bytes,
    generate_block_heatmap_from_bytes,
    hash_report_for_bytes,
    preprocess_image_bytes,
    render_tippett_plot_bytes,
    simulate_recompression_bytes,
)


def _make_jpeg_bytes(width: int = 96, height: int = 96, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class TestStegoProofPipeline(unittest.TestCase):
    def test_hashing_and_ist_timestamp(self) -> None:
        raw = b"forensic-exhibit-bytes"
        rep = hash_report_for_bytes(raw, file_name="exhibit.jpg")
        self.assertEqual(len(rep["sha256"]), 64)
        self.assertEqual(rep["size_bytes"], len(raw))
        self.assertEqual(rep["algorithm"], "SHA-256")
        self.assertIn("date_ist", rep)
        self.assertIn("time_ist", rep)

    def test_metadata_and_jpeg_structure_and_trailing_zip(self) -> None:
        jpeg = _make_jpeg_bytes()
        meta = extract_metadata_from_bytes(jpeg)
        self.assertTrue(meta["readable"])
        self.assertEqual(meta["format"], "JPEG")

        clean_struct = analyze_jpeg_bytes(jpeg, file_name="clean.jpg")
        self.assertTrue(clean_struct["is_jpeg"])
        self.assertTrue(clean_struct["eoi_found"])
        self.assertEqual(clean_struct["trailing_bytes_count"], 0)
        self.assertEqual(len(clean_struct["anomalies"]), 0)

        # Append an embedded ZIP signature after JPEG EOI
        appended = jpeg + b"PK\x03\x04hidden_archive_payload"
        anom_struct = analyze_jpeg_bytes(appended, file_name="stego_eof.jpg")
        self.assertGreater(anom_struct["trailing_bytes_count"], 0)
        self.assertTrue(any("ZIP" in s["signature"] for s in anom_struct["embedded_signatures"]))

    def test_block_heatmap_generation(self) -> None:
        jpeg = _make_jpeg_bytes(width=128, height=128)
        hm = generate_block_heatmap_from_bytes(jpeg, file_name="test.jpg", block_size=16)
        self.assertTrue(hm["readable"])
        self.assertEqual(hm["total_blocks"], 64)
        self.assertTrue(hm["heatmap_png_bytes"].startswith(b"\x89PNG"))

    def test_grouped_alaska2_splits_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cls in ("Cover", "JMiPOD", "JUNIWARD", "UERD"):
                (root / cls).mkdir()
                for idx in range(1, 21):
                    (root / cls / f"{idx:05d}.jpg").write_bytes(b"\xff\xd8\xff\xd9")

            out_dir = root / "splits"
            summary = build_alaska2_splits(root, out_dir, seed=42)
            self.assertEqual(summary["total_base_ids"], 20)
            self.assertEqual(summary["total_records"], 80)

            split_ids = {}
            for name in ("train", "calibration", "validation", "test"):
                lines = (out_dir / f"{name}.csv").read_text(encoding="utf-8").splitlines()[1:]
                split_ids[name] = {line.split(",")[0] for line in lines}

            # Verify pairwise disjoint base image IDs across all splits
            names = list(split_ids.keys())
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    self.assertEqual(len(split_ids[names[i]].intersection(split_ids[names[j]])), 0)

    def test_detector_forward_and_missing_checkpoint_guardrail(self) -> None:
        jpeg = _make_jpeg_bytes(width=256, height=256)
        x = preprocess_image_bytes(jpeg, image_size=256)
        self.assertEqual(tuple(x.shape), (1, 3, 256, 256))

        net = StegoNet().eval()
        logit = float(net(x).item())
        self.assertTrue(np.isfinite(logit))

        guard = StegoDetector(checkpoint_path="nonexistent_checkpoint.pt")
        res = guard.predict_logit_from_bytes(jpeg)
        self.assertFalse(res["available"])
        self.assertEqual(res["status"], "checkpoint_missing")

    def test_calibrator_valid_and_unreliable_guardrail_and_tippett(self) -> None:
        rng = np.random.default_rng(123)
        cal_y = np.array([0] * 150 + [1] * 150)
        cal_x = np.concatenate([rng.normal(-2.0, 0.8, 150), rng.normal(2.0, 0.8, 150)])
        val_y = np.array([0] * 80 + [1] * 80)
        val_x = np.concatenate([rng.normal(-2.0, 0.8, 80), rng.normal(2.0, 0.8, 80)])

        cal = ForensicLRCalibrator()
        metrics = cal.fit(cal_x, cal_y, val_x, val_y)
        self.assertTrue(metrics["reliable"])
        self.assertLess(metrics["cllr"], 0.4)

        good = cal.predict_lr(1.8)
        self.assertTrue(good["reliable"])
        self.assertGreater(good["lr_value"], 1.0)

        ood = cal.predict_lr(30.0)
        self.assertFalse(ood["reliable"])
        self.assertEqual(ood["status"], "LR not reliable")

        log10_lrs = cal.transform_log_lr(val_x) / np.log(10.0)
        tippett_png = render_tippett_plot_bytes(log10_lrs[val_y == 1], log10_lrs[val_y == 0])
        self.assertTrue(tippett_png.startswith(b"\x89PNG"))

    def test_simulated_recompression_and_pdf_report_generation(self) -> None:
        jpeg = _make_jpeg_bytes(width=320, height=240)
        degraded = simulate_recompression_bytes(jpeg, jpeg_quality=75, max_long_edge=200)
        with Image.open(BytesIO(degraded)) as img:
            self.assertEqual(max(img.size), 200)

        hash_info = hash_report_for_bytes(jpeg, file_name="exhibit.jpg")
        meta_info = extract_metadata_from_bytes(jpeg)
        jpeg_info = analyze_jpeg_bytes(jpeg, file_name="exhibit.jpg")
        hm_info = generate_block_heatmap_from_bytes(jpeg, file_name="exhibit.jpg", block_size=16)
        lr_unreliable = {
            "status": "LR not reliable",
            "reliable": False,
            "lr_value": "Suppressed (LR not reliable)",
            "log10_lr": "Suppressed",
            "reliability_note": "LR not reliable: simulated recompression OOD shift",
        }
        pdf_bytes = build_support_pdf_bytes(
            hash_info=hash_info,
            metadata_info=meta_info,
            jpeg_info=jpeg_info,
            heatmap_info=hm_info,
            lr_info=lr_unreliable,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 2000)


if __name__ == "__main__":
    unittest.main()
