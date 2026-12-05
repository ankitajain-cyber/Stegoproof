"""StegoProof Streamlit Web Interface (Phase 1: Deterministic Forensic Core)."""

import sys
from pathlib import Path

import streamlit as st

# Ensure local src/ package is importable regardless of working directory
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stegoproof import (
    __version__,
    analyze_jpeg_bytes,
    build_support_pdf_bytes,
    extract_metadata_from_bytes,
    generate_block_heatmap_from_bytes,
    hash_report_for_bytes,
)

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
    st.markdown(
        "**Pipeline Status**\n"
        "- Phase 1: Deterministic Core (Active)\n"
        "- Phase 3/4: Calibrated CNN Likelihood Ratio (Pending)"
    )

uploaded_file = st.file_uploader(
    "Upload an image exhibit for forensic inspection (JPEG, PNG, BMP, TIFF, WebP)",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
)

if uploaded_file is None:
    st.markdown(
        "Upload an image file above to compute its **SHA-256 digest**, inspect **EXIF/metadata**, "
        "audit **JPEG DQT/EOI structure & embedded file signatures**, generate a **block-wise "
        "statistical heatmap**, and export a **PDF forensic support document**."
    )
    st.stop()

raw_bytes = uploaded_file.getvalue()
file_name = uploaded_file.name

with st.spinner("Running deterministic forensic analysis..."):
    hash_info = hash_report_for_bytes(raw_bytes, file_name=file_name)
    meta_info = extract_metadata_from_bytes(raw_bytes)
    jpeg_info = analyze_jpeg_bytes(raw_bytes, file_name=file_name)
    heatmap_info = generate_block_heatmap_from_bytes(
        raw_bytes,
        file_name=file_name,
        block_size=block_size,
        alpha=overlay_alpha,
    )
    pdf_bytes = build_support_pdf_bytes(
        hash_info=hash_info,
        metadata_info=meta_info,
        jpeg_info=jpeg_info,
        heatmap_info=heatmap_info,
        lr_info=None,
    )

# Top-level summary metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("File Size", f"{hash_info['size_bytes']:,} B")
m2.metric(
    "Format & Resolution",
    f"{meta_info.get('format', 'N/A')} ({meta_info.get('width', '?')}x{meta_info.get('height', '?')})"
    if meta_info.get("readable")
    else "Unreadable",
)
m3.metric(
    "JPEG Anomalies",
    len(jpeg_info.get("anomalies", [])) if jpeg_info.get("is_jpeg") else "N/A (Non-JPEG)",
)
m4.metric(
    "Suspicious Blocks (z >= 2.5)",
    f"{heatmap_info.get('suspicious_block_count', 0)} / {heatmap_info.get('total_blocks', 0)}"
    if heatmap_info.get("readable")
    else "N/A",
)

# PDF Download bar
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
    st.code(f"SHA-256: {hash_info['sha256']}", language="text")
    c1, c2 = st.columns(2)
    with c1:
        st.write(f"**File Name:** `{hash_info['file_name']}`")
        st.write(f"**Algorithm:** {hash_info['algorithm']}")
        st.write(f"**IST Timestamp:** {hash_info['date_ist']} {hash_info['time_ist']} IST")
    with c2:
        if meta_info.get("readable"):
            st.write(f"**Container / Color Mode:** {meta_info.get('format')} / {meta_info.get('mode')}")
            st.write(f"**EXIF Present:** {'Yes' if meta_info.get('has_exif') else 'No'}")
            st.write(f"**GPS Present:** {'Yes' if meta_info.get('gps_present') else 'No'}")
            st.write(f"**ICC Profile:** {'Present' if meta_info.get('has_icc_profile') else 'Absent'}")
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
            st.image(raw_bytes, caption="Original Exhibit Image", use_container_width=True)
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
    st.subheader("Calibrated Likelihood Ratio (LR) Evaluation")
    st.warning(
        "**Phase 4 Model Pending:** The CNN steganalysis detector and LR calibrator "
        "(logistic regression / PAV + Cllr/ECE reliability check) will connect here in Phase 4. "
        "When calibration error exceeds valid bounds (e.g., severe social-app recompression), "
        "this panel will explicitly output **'LR not reliable'**."
    )
