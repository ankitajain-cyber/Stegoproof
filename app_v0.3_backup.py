"""StegoProof Streamlit Web Interface (Deterministic Core + Calibrated LR + Robustness).

UI v0.3: dark forensic workbench. All analysis logic and reliability guardrails
are unchanged from v0.2.0; only presentation was upgraded.
"""

import html
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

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

from stegoproof.statistical_tests import analyze_statistical_tests_from_bytes

PROD_MODEL_DIR = ROOT_DIR / "models" / "production"
DEFAULT_CKPT_PATH = PROD_MODEL_DIR / "stegonet_best.pt"
DEFAULT_CAL_JSON = PROD_MODEL_DIR / "calibrator.json"
DEFAULT_VAL_CSV = PROD_MODEL_DIR / "validation_scores.csv"

ACCENT = "#38BDF8"
OK_COLOR = "#34D399"
WARN_COLOR = "#FBBF24"
BAD_COLOR = "#F87171"

CUSTOM_CSS = """
<style>
.block-container { padding-top: 2.2rem; max-width: 1280px; }
.sp-hero {
  border: 1px solid #1E2A44; border-radius: 0.75rem; padding: 1.1rem 1.4rem;
  background: linear-gradient(135deg, #0F1A30 0%, #0B1120 100%);
  margin-bottom: 0.9rem;
}
.sp-hero h1 { margin: 0; font-size: 1.7rem; letter-spacing: 0.01em; }
.sp-hero p { margin: 0.25rem 0 0 0; color: #94A3B8; font-size: 0.92rem; }
.sp-scope {
  border-left: 3px solid #38BDF8; background: #0F1A30; color: #CBD5E1;
  padding: 0.65rem 1rem; border-radius: 0.4rem; font-size: 0.88rem; margin-bottom: 1rem;
}
.st-key-kpi_strip [data-testid="stMetric"],
.st-key-jpeg_kpis [data-testid="stMetric"],
.st-key-val_kpis [data-testid="stMetric"] {
  background: #111B2E; border: 1px solid #1E2A44; border-radius: 0.6rem;
  padding: 0.8rem 1rem;
}
.st-key-kpi_strip [data-testid="stMetricLabel"],
.st-key-jpeg_kpis [data-testid="stMetricLabel"],
.st-key-val_kpis [data-testid="stMetricLabel"] { color: #94A3B8; }
.sp-verdict {
  border: 1px solid; border-radius: 0.7rem; padding: 1rem 1.3rem; margin-bottom: 1rem;
}
.sp-verdict .sp-v-title { font-size: 1.15rem; font-weight: 700; margin: 0 0 0.3rem 0; }
.sp-verdict .sp-v-body { color: #CBD5E1; font-size: 0.92rem; margin: 0; }
.sp-chip {
  display: inline-block; padding: 0.1rem 0.6rem; border-radius: 999px; font-size: 0.78rem;
  border: 1px solid #1E2A44; background: #111B2E; margin-right: 0.4rem; color: #CBD5E1;
}
.sp-hash {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  background: #0A0F1C; border: 1px solid #1E2A44; border-radius: 0.5rem;
  padding: 0.7rem 0.9rem; word-break: break-all; font-size: 0.86rem; color: #7DD3FC;
}
</style>
"""


def esc(value: Any) -> str:
    """HTML-escape any value before placing it in raw HTML."""
    return html.escape(str(value))


def verdict_banner(title: str, body: str, color: str) -> str:
    return (
        f'<div class="sp-verdict" style="border-color:{color};background:{color}14;">'
        f'<p class="sp-v-title" style="color:{color};">{esc(title)}</p>'
        f'<p class="sp-v-body">{esc(body)}</p></div>'
    )


def format_metric(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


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
st.html(CUSTOM_CSS)

st.html(
    '<div class="sp-hero">'
    "<h1>StegoProof &mdash; Forensic Image Steganalysis</h1>"
    f"<p>Version {esc(__version__)} &nbsp;|&nbsp; Calibrated Likelihood-Ratio &amp; "
    "Deterministic Image Forensics Framework</p></div>"
)
st.html(
    '<div class="sp-scope"><b>Forensic Reporting Scope:</b> StegoProof outputs a technical '
    "forensic support document (<b>not</b> a legal certificate) to support Section 63(4) "
    "certification under the Bharatiya Sakshya Adhiniyam (BSA), 2023 when executed by an "
    "authorized signatory.</div>"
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
    st.subheader("Pipeline Status")

    def _status_line(label: str, ok: bool, ok_text: str, bad_text: str) -> str:
        color = OK_COLOR if ok else WARN_COLOR
        text = ok_text if ok else bad_text
        return (
            f'<div style="margin:0.25rem 0;font-size:0.88rem;">'
            f'<span style="color:{color};">&#9679;</span> {esc(label)}: '
            f'<span style="color:#94A3B8;">{esc(text)}</span></div>'
        )

    st.html(
        _status_line("Deterministic Core", True, "Active", "")
        + _status_line(
            "StegoNet Checkpoint",
            ckpt_exists,
            "Loaded",
            "Awaiting models/production/stegonet_best.pt",
        )
        + _status_line(
            "LR Calibrator",
            cal_exists,
            "Loaded",
            "Awaiting models/production/calibrator.json",
        )
    )

uploaded_file = st.file_uploader(
    "Upload an image exhibit for forensic inspection (JPEG, PNG, BMP, TIFF, WebP)",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
)

if uploaded_file is None:
    st.html(
        '<div class="sp-scope">Upload an image to compute its <b>SHA-256 digest</b>, inspect '
        "<b>EXIF/metadata</b>, audit <b>JPEG DQT/EOI structure &amp; embedded file signatures</b>, "
        "generate a <b>block-wise statistical heatmap</b>, evaluate a <b>calibrated Likelihood "
        "Ratio (LR)</b> with reliability guardrails, and export a <b>PDF forensic support "
        "document</b>.</div>"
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

    stat_info = analyze_statistical_tests_from_bytes(working_bytes, file_name=file_name)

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

# ---------------------------------------------------------------- KPI strip
with st.container(key="kpi_strip"):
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

tab_integrity, tab_jpeg, tab_heatmap, tab_stats, tab_lr = st.tabs(
    [
        "1. Integrity & Metadata",
        "2. JPEG Structure & Signatures",
        "3. Statistical Block Heatmap",
        "4. Statistical Screening Tests",
        "5. Calibrated Likelihood Ratio (LR)",
    ]
)

# --------------------------------------------------------------- Tab 1
with tab_integrity:
    st.subheader("Cryptographic Hash & Timestamp (IST)")
    st.html(
        f'<div style="color:#94A3B8;font-size:0.82rem;margin-bottom:0.3rem;">'
        f"SHA-256 (original uploaded bytes)</div>"
        f'<div class="sp-hash">{esc(hash_info["sha256"])}</div>'
    )
    st.code(hash_info["sha256"], language="text")  # copy button for the exhibit log
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Exhibit**")
            st.write(f"**File Name:** `{hash_info['file_name']}`")
            st.write(f"**Algorithm:** {hash_info['algorithm']}")
            st.write(f"**IST Timestamp:** {hash_info['date_ist']} {hash_info['time_ist']} IST")
    with c2:
        with st.container(border=True):
            st.markdown("**Image Properties**")
            if meta_info.get("readable"):
                st.write(f"**Container / Color Mode:** {meta_info.get('format')} / {meta_info.get('mode')}")
                st.write(f"**Resolution:** {meta_info.get('width')} x {meta_info.get('height')} px")
                st.write(f"**EXIF Present:** {'Yes' if meta_info.get('has_exif') else 'No'}")
                st.write(f"**GPS Present:** {'Yes' if meta_info.get('gps_present') else 'No'}")
            else:
                st.error(meta_info.get("error", "Unable to read image metadata."))

    if meta_info.get("readable") and meta_info.get("exif"):
        with st.expander("Extracted EXIF Tags"):
            st.json(meta_info["exif"])
    if meta_info.get("gps_present"):
        with st.expander("Extracted GPS Metadata"):
            st.json(meta_info["gps"])

# --------------------------------------------------------------- Tab 2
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

        with st.container(key="jpeg_kpis"):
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

# --------------------------------------------------------------- Tab 3
with tab_heatmap:
    st.subheader("Block-Wise High-Pass Residual & LSB Transition Heatmap")
    if not heatmap_info.get("readable"):
        st.error(heatmap_info.get("error", "Could not compute heatmap."))
    else:
        col_orig, col_heat = st.columns(2)
        with col_orig:
            st.image(working_bytes, caption="Analyzed Image Stream", width="stretch")
        with col_heat:
            st.image(
                heatmap_info["heatmap_png_bytes"],
                caption=f"Statistical Anomaly Overlay ({heatmap_info['grid_rows']}x{heatmap_info['grid_cols']} blocks)",
                width="stretch",
            )

        st.html(
            f'<span class="sp-chip">Max z-score: <b>{esc(heatmap_info["max_anomaly_z_score"])}</b></span>'
            f'<span class="sp-chip">Mean z-score: <b>{esc(heatmap_info["mean_anomaly_z_score"])}</b></span>'
            f'<span class="sp-chip">Suspicious blocks (z &ge; 2.5): '
            f'<b>{esc(heatmap_info["suspicious_block_count"])}</b></span>'
        )
        if heatmap_info.get("top_suspicious_blocks"):
            st.subheader("Top Anomalous Spatial Blocks")
            st.table(heatmap_info["top_suspicious_blocks"])

# --------------------------------------------------------------- Tab 4 (statistical screening)
with tab_stats:
    st.subheader("Classical Statistical Screening Tests")
    if not stat_info.get("readable"):
        st.error(stat_info.get("error", "Statistical tests could not be run."))
    else:
        if stat_info.get("plausibility_warning"):
            st.html(
                verdict_banner(
                    "Pixel-domain results inconclusive for this image",
                    stat_info["plausibility_warning"],
                    WARN_COLOR,
                )
            )
        elif stat_info.get("any_elevated"):
            st.html(verdict_banner("Elevated indicator(s) found", stat_info["summary"], WARN_COLOR))
        else:
            st.html(verdict_banner("No elevated indicators", stat_info["summary"], ACCENT))

        rows = []
        for t in stat_info.get("tests", []):
            if t.get("indicator") == "inconclusive" and stat_info.get("plausibility_warning"):
                value = "withheld (inconclusive)"
            elif t.get("p_embedding") is not None:
                value = f"p(embedding) = {t['p_embedding']}"
            elif t.get("estimated_rate") is not None:
                value = f"estimated rate = {t['estimated_rate']}"
            else:
                value = "-"
            rows.append(
                {
                    "Test": t["name"],
                    "Result": t.get("indicator", "-"),
                    "Value": value,
                    "Note": t.get("note", ""),
                }
            )
        st.table(rows)

        for t in stat_info.get("tests", []):
            if t.get("per_channel") and not stat_info.get("plausibility_warning"):
                st.caption(f"{t['name']} per channel: {t['per_channel']}")

        with st.expander("Limitations of these tests (read before relying on them)"):
            for item in stat_info.get("limitations", []):
                st.markdown(f"- {item}")

# --------------------------------------------------------------- Tab 5 (LR)
with tab_lr:
    st.subheader("Calibrated Likelihood Ratio (LR) & Reliability Audit")

    if lr_info.get("reliable"):
        st.html(
            verdict_banner(
                f"{lr_info['status']}",
                str(lr_info.get("verbal_scale", "")) or "Calibrated LR passed the reliability checks.",
                OK_COLOR,
            )
        )
        c_lr1, c_lr2, c_lr3 = st.columns(3)
        c_lr1.metric("Calibrated Likelihood Ratio (LR)", lr_info["lr_value"])
        c_lr2.metric("log10(LR)", lr_info["log10_lr"])
        c_lr3.metric("Raw StegoNet Logit s(x)", lr_info.get("raw_logit", "N/A"))
    else:
        st.html(
            verdict_banner(
                "LR not reliable",
                "No weight-of-evidence value is reported for this exhibit. "
                + str(lr_info.get("reliability_note", "")),
                BAD_COLOR,
            )
        )
        if lr_info.get("raw_logit") is not None:
            st.caption(
                f"Raw detector logit s(x) = {lr_info['raw_logit']} "
                "(shown for the record only; suppressed from LR conversion and not a probability)."
            )

    vm = lr_info.get("validation_metrics")
    if vm:
        st.subheader("Held-Out Validation Calibration Metrics")
        shown = [
            ("roc_auc", "ROC-AUC"),
            ("eer", "EER"),
            ("cllr", "Cllr"),
            ("cllr_min", "Cllr (min)"),
            ("cllr_cal", "Cllr (cal)"),
            ("ece", "ECE"),
        ]
        present = [(k, label) for k, label in shown if isinstance(vm, dict) and k in vm]
        if present:
            with st.container(key="val_kpis"):
                cols = st.columns(len(present))
                for col, (k, label) in zip(cols, present):
                    col.metric(label, format_metric(vm[k]))
        if isinstance(vm, dict) and vm.get("unreliable_reasons"):
            st.markdown("**Why the calibration is flagged unreliable:**")
            for reason in vm["unreliable_reasons"]:
                st.markdown(f"- {reason}")
        with st.expander("Raw validation metrics (JSON)"):
            st.json(vm)

    if tippett_png_bytes is not None:
        st.subheader("Validation Tippett Plot (Empirical LR Exceedance Curves)")
        st.image(tippett_png_bytes, width="content")
