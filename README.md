# StegoProof

StegoProof is a Python and Streamlit digital image steganalysis and forensic validation workbench built around reliability guardrails. Rather than reporting unverified model scores or legal conclusions, it combines SHA-256 and IST integrity logging, structural and statistical checks, likelihood-ratio calibration guardrails, and technical support PDFs aligned with Section 63(4) of the Bharatiya Sakshya Adhiniyam (BSA), 2023.

## Key Capabilities

- **Cryptographic Integrity & Chain of Custody:** Computes SHA-256 digests and IST timestamps for uploaded exhibits.
- **Metadata & JPEG Structure Inspection:** Extracts EXIF, GPS, and JPEG COM metadata, and checks JPEG SOI/EOI markers, trailing bytes after EOI, quantization tables (DQT), and embedded file signatures.
- **Block-Wise Anomaly Heatmaps:** Computes local high-pass residual and LSB transition anomaly scores across 16x16 pixel blocks.
- **Classical Statistical Screening:** Runs format-aware screening tests (chi-square pairs and RS analysis on pixel-domain/PNG exhibits; approximate DCT chi-square on JPEG exhibits) with explicit applicability rules and limitations.
- **Calibrated Likelihood Ratio & Reliability Guardrails:** Evaluates `Cllr`, `ECE`, and `EER` with Tippett plots and automatically suppresses LR values (`LR not reliable`) when reliability thresholds are exceeded.
- **Section 63(4) BSA Support PDF Export:** Generates a technical support document (clearly marked as technical support rather than a legal certificate) covering exhibit integrity, structural and block findings, statistical screening, calibration status, and methodological limitations.

## Project Layout

- `app.py` — Streamlit application (`Integrity and metadata`, `JPEG structure`, `Block heatmap`, `Screening tests`, and `Likelihood ratio` tabs plus PDF download).
- `src/stegoproof/` — Core modules for hashing, metadata, JPEG parsing, block heatmaps, statistical screening, detector inference, calibration, recompression simulation, and PDF report generation.
- `scripts/train_stegonet_kaggle.py` — Training script for ALASKA2 grouped splits (`StegoNet-EffNetB0` and `StegoNet-SRM`) with `--smoke-test` support.
- `tests/` — Pipeline and statistical screening unit tests (`test_pipeline.py` and `test_statistical_tests.py`).

## Running Tests & App

```powershell
python -m unittest tests\test_pipeline.py -v
python tests\test_statistical_tests.py
streamlit run app.py
