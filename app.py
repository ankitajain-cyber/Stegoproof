"""StegoProof Streamlit Web Interface (Deterministic Core + Calibrated LR + Robustness)."""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stegoproof import (
    RECOMPRESSION_TIERS,
    ForensicLRCalibrator,
    StegoDetector,
    __version__,
    analyze_jpeg_bytes,
    build_support_pdf_bytes,
    extract_metadata_from_bytes,
    generate_block_heatmap_from_bytes,
    hash_report_for_bytes,
    load_scores_csv,
    render_tippett_plot_bytes,
    simulate_recompression_bytes,
)

PROD_MODEL_DIR = ROOT_DIR / "models" / "production"
DEFAULT_CKPT_PATH = PROD_MODEL_DIR / "stegonet_best.pt"
DEFAULT_CAL_JSON = PROD_MODEL_DIR / "calibrator.json"
DEFAULT_VAL_CSV = PROD_MODEL_DIR / "validation_scores.csv"


@st.cache_resource
def load_ml_artifacts(
    ckpt_path_str: str,
    cal_json_str: str,
    val_csv_str: str,
) -> Tuple[StegoDetector, Optional[ForensicLRCalibrator], Optional[bytes]]:
    """Load StegoNet checkpoint, fitted LR calibrator, and reference Tippett plot."""
    detector = StegoDetector(checkpoint_path=ckpt_path_str)
    calibrator: Optional[ForensicLRCalibrator] = None
    tippett_bytes: Optional[bytes] = None

    cal_path = Path(cal_json_str)
    if cal_path.is_file():
        calibrator = ForensicLRCalibrator.load(cal_path)
        val_csv = Path(val_csv_str)
        if val_csv.is_file():
            val_x, val_y = load_scores_csv(val_csv)
            log10_lrs = calibrator.transform_log_lr(val_x) / np.log(10.0)
            tippett_bytes = render_tippett_plot_bytes(
                log10_lrs[val_y == 1],
                log10_lrs[val_y == 0],
            )
    return detector, calibrator, tippett_bytes


st.set_page_config(
    page_title="StegoProof — Forensic Steganalysis",
    page_icon="🔍",
    layout="wide",
)

st.title("StegoProof — Forensic Image Steganalysis")
st.caption(
    f"Version {__version__} | Calibrated Likelihood-Ratio & Deterministic Image Forensics Framework"
)

st.info(
    "**Forensic Reporting Scope:** StegoProof outputs a technical forensic support document "
    "(**not** a legal certificate) to support Section 63(4) certification under the "
    "Bharatiya Sakshya Adhiniyam (BSA), 2023 when executed by an authorized signatory."
)

with st.sidebar:
    st.header("Analysis Parameters")
    block_size = st.selectbox(
        "Heatmap Block Size (px)",
        options=[8, 16, 32],
        index=1,
        help="Grid block dimensions for high-pass residual and LSB transition analysis.",
    )
    overlay_alpha = st.slider(
        "Heatmap Overlay Opacity",
        min_value=0.20,
        max_value=0.80,
        value=0.48,
        step=0.04,
    )
    st.divider()
    st.subheader("Robustness / Channel Simulation")
    tier_key = st.selectbox(
        "Exhibit Channel Condition",
        options=list(RECOMPRESSION_TIERS.keys()),
        format_func=lambda k: RECOMPRESSION_TIERS[k]["label"],
        help="Simulate social-app resize/recompression to observe calibration reliability degradation.",
    )
    st.divider()
    ckpt_exists = DEFAULT_CKPT_PATH.is_file()
    cal_exists = DEFAULT_CAL_JSON.is_file()
    st.markdown(
        "**Pipeline Status**\n"
        "- Deterministic Core: Active\n"
        f"- StegoNet Checkpoint: {'Loaded' if ckpt_exists else 'Awaiting models/production/stegonet_best.pt'}\n"
        f"- LR Calibrator: {'Loaded' if cal_exists else 'Awaiting models/production/calibrator.json'}"
    )

uploaded_file = st.file_uploader(
    "Upload an image exhibit for forensic inspection (JPEG, PNG, BMP, TIFF, WebP)",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
)

if uploaded_file is None:
    st.markdown(
        "Upload an image file above to compute its **SHA-256 digest**, inspect **EXIF/metadata**, "
        "audit **JPEG DQT/EOI structure & embedded file signatures**, generate a **block-wise "
        "statistical heatmap**, evaluate **calibrated Likelihood Ratio (LR)** with reliability "
        "guardrails, and export a **PDF forensic support document**."
    )
    st.stop()

original_bytes = uploaded_file.getvalue()
file_name = uploaded_file.name
tier_cfg = RECOMPRESSION_TIERS[tier_key]

if tier_key == "clean_original":
    working_bytes = original_bytes
    degraded_reason = None
else:
    working_bytes = simulate_recompression_bytes(
        original_bytes,
        jpeg_quality=tier_cfg["jpeg_quality"],
        max_long_edge=tier_cfg["max_long_edge"],
    )
    degraded_reason = (
        f"Simulated channel recompression applied ({tier_cfg['label']}); "
        "training distribution mismatch may invalidate LR calibration"
    )
    st.warning(
        f"**Simulated Channel Degradation Active:** {tier_cfg['description']} "
        "Primary SHA-256 is computed on the unmodified uploaded exhibit; structural and ML checks "
        "reflect the simulated degraded stream."
    )

with st.spinner("Running deterministic & calibrated forensic analysis..."):
    # Always hash original uploaded exhibit bytes for chain-of-custody integrity
    hash_info = hash_report_for_bytes(original_bytes, file_name=file_name)
    meta_info = extract_metadata_from_bytes(working_bytes)
    jpeg_info = analyze_jpeg_bytes(working_bytes, file_name=file_name)
    heatmap_info = generate_block_heatmap_from_bytes(
        working_bytes,
        file_name=file_name,
        block_size=block_size,
        alpha=overlay_alpha,
    )

    detector, calibrator, tippett_png_bytes = load_ml_artifacts(
        str(DEFAULT_CKPT_PATH),
        str(DEFAULT_CAL_JSON),
        str(DEFAULT_VAL_CSV),
    )
    det_out = detector.predict_logit_from_bytes(working_bytes)

    if det_out["available"] and calibrator is not None:
        lr_info = calibrator.predict_lr(
            det_out["raw_logit"],
            force_unreliable_reason=degraded_reason,
        )
        lr_info["raw_logit"] = det_out["raw_logit"]
    elif det_out["available"]:
        lr_info = {
            "status": "LR not reliable",
            "reliable": False,
            "raw_logit": det_out["raw_logit"],
            "lr_value": "Suppressed (Calibrator missing)",
            "log10_lr": "Suppressed",
            "reliability_note": "LR not reliable: calibrator.json not found in models/production/.",
        }
    else:
        lr_info = {
            "status": "LR not reliable",
            "reliable": False,
            "raw_logit": None,
            "lr_value": "Pending trained checkpoint",
            "log10_lr": "Pending",
            "reliability_note": f"LR not reliable: {det_out.get('reason', 'Model checkpoint not loaded.')}",
        }

    pdf_bytes = build_support_pdf_bytes(
        hash_info=hash_info,
        metadata_info=meta_info,
        jpeg_info=jpeg_info,
        heatmap_info=heatmap_info,
        lr_info=lr_info,
        tippett_png_bytes=tippett_png_bytes,
    )

# Top-level summary metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Exhibit Size", f"{hash_info['size_bytes']:,} B")
m2.metric(
    "JPEG Anomalies",
    len(jpeg_info.get("anomalies", [])) if jpeg_info.get("is_jpeg") else "N/A (Non-JPEG)",
)
m3.metric(
    "Suspicious Blocks (z >= 2.5)",
    f"{heatmap_info.get('suspicious_block_count', 0)} / {heatmap_info.get('total_blocks', 0)}"
    if heatmap_info.get("readable")
    else "N/A",
)
m4.metric(
    "Calibrated LR Status",
    f"LR = {lr_info['lr_value']}" if lr_info.get("reliable") else "LR not reliable",
)

st.download_button(
    label="Download PDF Forensic Support Document (Section 63(4) BSA Support)",
    data=pdf_bytes,
    file_name=f"StegoProof_Support_{Path(file_name).stem}.pdf",
    mime="application/pdf",
    type="primary",
)

tab_integrity, tab_jpeg, tab_heatmap, tab_lr = st.tabs(
    [
        "1. Integrity & Metadata",
        "2. JPEG Structure & Signatures",
        "3. Statistical Block Heatmap",
        "4. Calibrated Likelihood Ratio (LR)",
    ]
)

with tab_integrity:
    st.subheader("Cryptographic Hash & Timestamp (IST)")
    st.code(f"SHA-256 (Original Uploaded Bytes): {hash_info['sha256']}", language="text")
    c1, c2 = st.columns(2)
    with c1:
        st.write(f"**File Name:** `{hash_info['file_name']}`")
        st.write(f"**Algorithm:** {hash_info['algorithm']}")
        st.write(f"**IST Timestamp:** {hash_info['date_ist']} {hash_info['time_ist']} IST")
    with c2:
        if meta_info.get("readable"):
            st.write(f"**Container / Color Mode:** {meta_info.get('format')} / {meta_info.get('mode')}")
            st.write(f"**Resolution:** {meta_info.get('width')} x {meta_info.get('height')} px")
            st.write(f"**EXIF Present:** {'Yes' if meta_info.get('has_exif') else 'No'}")
            st.write(f"**GPS Present:** {'Yes' if meta_info.get('gps_present') else 'No'}")
        else:
            st.error(meta_info.get("error", "Unable to read image metadata."))

    if meta_info.get("readable") and meta_info.get("exif"):
        st.subheader("Extracted EXIF Tags")
        st.json(meta_info["exif"])
    if meta_info.get("gps_present"):
        st.subheader("Extracted GPS Metadata")
        st.json(meta_info["gps"])

with tab_jpeg:
    st.subheader("JPEG Marker, Quantization Table & Overlay Inspection")
    if not jpeg_info.get("is_jpeg"):
        st.warning(jpeg_info.get("error", "Not a JPEG stream; DQT/EOI checks skipped."))
    else:
        anomalies = jpeg_info.get("anomalies", [])
        if anomalies:
            for item in anomalies:
                st.error(item)
        else:
            st.success("No structural JPEG anomalies detected (valid SOI/EOI, zero trailing bytes, standard DQT presence).")

        j1, j2, j3 = st.columns(3)
        j1.metric("EOI Offset (0xFFD9)", jpeg_info.get("eoi_offset") if jpeg_info.get("eoi_found") else "Missing")
        j2.metric("Trailing Bytes After EOI", jpeg_info.get("trailing_bytes_count", 0))
        j3.metric("Quantization Tables (DQT)", jpeg_info.get("quantization_table_count", 0))

        if jpeg_info.get("trailing_preview_hex"):
            st.write("**Trailing Bytes Hex Preview (first 32 bytes):**")
            st.code(jpeg_info["trailing_preview_hex"], language="text")

        if jpeg_info.get("embedded_signatures"):
            st.subheader("Embedded File Signatures Detected")
            st.table(jpeg_info["embedded_signatures"])

        if jpeg_info.get("quantization_tables"):
            st.subheader("Quantization Tables Summary")
            q_summary = [
                {
                    "Table ID": t["table_id"],
                    "Precision (bits)": t["precision_bits"],
                    "Min": t["min_val"],
                    "Max": t["max_val"],
                    "Mean": t["mean_val"],
                    "All-1s": t["all_ones"],
                }
                for t in jpeg_info["quantization_tables"]
            ]
            st.table(q_summary)

with tab_heatmap:
    st.subheader("Block-Wise High-Pass Residual & LSB Transition Heatmap")
    if not heatmap_info.get("readable"):
        st.error(heatmap_info.get("error", "Could not compute heatmap."))
    else:
        col_orig, col_heat = st.columns(2)
        with col_orig:
            st.image(working_bytes, caption="Analyzed Image Stream", use_container_width=True)
        with col_heat:
            st.image(
                heatmap_info["heatmap_png_bytes"],
                caption=f"Statistical Anomaly Overlay ({heatmap_info['grid_rows']}x{heatmap_info['grid_cols']} blocks)",
                use_container_width=True,
            )

        st.write(
            f"**Max Anomaly z-Score:** `{heatmap_info['max_anomaly_z_score']}` | "
            f"**Mean Anomaly z-Score:** `{heatmap_info['mean_anomaly_z_score']}` | "
            f"**Suspicious Blocks (z >= 2.5):** `{heatmap_info['suspicious_block_count']}`"
        )
        if heatmap_info.get("top_suspicious_blocks"):
            st.subheader("Top Anomalous Spatial Blocks")
            st.table(heatmap_info["top_suspicious_blocks"])

with tab_lr:
    st.subheader("Calibrated Likelihood Ratio (LR) & Reliability Audit")
    if lr_info.get("reliable"):
        st.success(f"**Status:** {lr_info['status']} — {lr_info.get('verbal_scale', '')}")
        c_lr1, c_lr2, c_lr3 = st.columns(3)
        c_lr1.metric("Calibrated Likelihood Ratio (LR)", lr_info["lr_value"])
        c_lr2.metric("log10(LR)", lr_info["log10_lr"])
        c_lr3.metric("Raw StegoNet Logit s(x)", lr_info.get("raw_logit", "N/A"))
    else:
        st.error(f"**Status: LR not reliable** — {lr_info.get('reliability_note', '')}")
        if lr_info.get("raw_logit") is not None:
            st.write(f"**Unreliable Raw Detector Logit s(x):** `{lr_info['raw_logit']}` (suppressed from LR conversion)")

    if lr_info.get("validation_metrics"):
        st.subheader("Held-Out Validation Calibration Metrics")
        st.json(lr_info["validation_metrics"])

    if tippett_png_bytes is not None:
        st.subheader("Validation Tippett Plot (Empirical LR Exceedance Curves)")
        st.image(tippett_png_bytes, use_container_width=False)
