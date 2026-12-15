"""StegoProof Streamlit Web Interface (Deterministic Core + Calibrated LR + Robustness).

UI v0.4: examination-sheet layout. Analysis logic and reliability guardrails are unchanged
from v0.2.0; only presentation was redesigned.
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
from stegoproof.model_fetch import ensure_model_files
from stegoproof.statistical_tests import analyze_statistical_tests_from_bytes

PROD_MODEL_DIR = ROOT_DIR / "models" / "production"
DEFAULT_CKPT_PATH = PROD_MODEL_DIR / "stegonet_best.pt"
DEFAULT_CAL_JSON = PROD_MODEL_DIR / "calibrator.json"
DEFAULT_VAL_CSV = PROD_MODEL_DIR / "validation_scores.csv"
MODEL_MANIFEST = ROOT_DIR / "model_manifest.json"
FETCH_STATUS_LEVEL = {"verified": "ok", "downloaded": "ok", "mismatch": "caution", "failed": "alert"}

# Palette: graphite ink, bone text, brass accent. Status colours carry meaning only.
BRASS = "#C9A96A"
STATUS_COLORS = {
    "ok": "#78B89E",       # sage: a check passed
    "info": "#8DB4D6",     # steel: neutral measurement
    "caution": "#E3A04F",  # amber: needs an examiner's attention
    "alert": "#E0786C",    # brick: do not rely on this
    "na": "#6B7788",       # grey: not applicable
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Geist+Mono:wght@400;500&display=swap');

:root {
  --ink: #10151B; --panel: #171D25; --raised: #1E2630; --line: #2B3542;
  --bone: #E9E6DF; --mute: #93A0AF; --brass: #C9A96A;
  --sans: 'Geist', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
  --mono: 'Geist Mono', ui-monospace, 'Cascadia Mono', Consolas, monospace;
}

.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp td, .stApp th,
[data-testid="stMetricLabel"], [data-testid="stMetricValue"], [role="tab"] {
  font-family: var(--sans);
}
.stApp code, .stApp pre, .stApp pre * { font-family: var(--mono) !important; }

.block-container { max-width: 1180px; padding-top: 1.4rem; padding-bottom: 4rem; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #0C1015; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-size: 0.95rem; font-weight: 600; }

/* ---------- masthead ---------- */
.sp-mast { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
  padding: 0.2rem 0 0.9rem 0; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
.sp-brand { font-size: 1.55rem; font-weight: 650; letter-spacing: -0.015em; color: var(--bone); }
.sp-brand::before { content: ""; display: inline-block; width: 0.62rem; height: 0.62rem;
  background: var(--brass); margin-right: 0.6rem; transform: translateY(-0.12rem); }
.sp-sub { color: var(--mute); font-size: 0.9rem; }
.sp-scope { color: var(--mute); font-size: 0.82rem; line-height: 1.5; margin: 0.7rem 0 1.4rem 0;
  max-width: 78ch; }
.sp-scope b { color: var(--bone); font-weight: 600; }

/* ---------- exhibit sheet ---------- */
.sp-sheet { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); gap: 2.4rem;
  border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
  padding: 1.5rem 0; margin: 1.2rem 0 1rem 0; }
.sp-fname { font-size: 1.5rem; font-weight: 600; letter-spacing: -0.01em; color: var(--bone);
  overflow-wrap: anywhere; }
.sp-meta { color: var(--mute); font-size: 0.85rem; margin-top: 0.3rem; }
.sp-hash { font-family: var(--mono); font-size: 1.02rem; line-height: 1.75; color: var(--brass);
  margin-top: 1.1rem; letter-spacing: 0.02em; }
.sp-hashcap { color: var(--mute); font-size: 0.78rem; margin-top: 0.2rem; }
@media (max-width: 860px) { .sp-sheet { grid-template-columns: minmax(0, 1fr); gap: 1.2rem; } }

/* ---------- ledger (findings and empty-state rows) ---------- */
.sp-ledger { display: flex; flex-direction: column; }
.sp-row { display: grid; grid-template-columns: 11.5rem minmax(0, 1fr); gap: 1rem;
  padding: 0.62rem 0; border-bottom: 1px solid var(--line); align-items: baseline; }
.sp-row:last-child { border-bottom: none; }
.sp-row-label { color: var(--mute); font-size: 0.88rem; }
.sp-row-val { color: var(--bone); font-size: 0.93rem; line-height: 1.4; }
.sp-dot { display: inline-block; width: 0.55rem; height: 0.55rem; margin-right: 0.55rem;
  border-radius: 1px; transform: translateY(0.02rem); }
.sp-compact .sp-row { grid-template-columns: 7.5rem minmax(0, 1fr); gap: 0.6rem; }
@media (max-width: 560px) { .sp-row { grid-template-columns: minmax(0, 1fr); gap: 0.15rem; } }

/* ---------- empty state ---------- */
.sp-empty-title { font-size: 1.35rem; font-weight: 600; margin: 1.6rem 0 0.3rem 0; letter-spacing: -0.01em; }
.sp-empty-lead { color: var(--mute); font-size: 0.95rem; margin-bottom: 0.8rem; max-width: 70ch; }

/* ---------- verdict / finding band ---------- */
.sp-verdict { border-left: 3px solid; padding: 0.7rem 1.1rem; margin: 0.4rem 0 1.1rem 0;
  background: var(--panel); border-radius: 0 0.375rem 0.375rem 0; }
.sp-verdict .sp-v-title { font-size: 1.08rem; font-weight: 600; margin: 0 0 0.2rem 0; }
.sp-verdict .sp-v-body { color: var(--mute); font-size: 0.9rem; line-height: 1.5; margin: 0; }

.sp-chip { display: inline-block; padding: 0.12rem 0.65rem; border: 1px solid var(--line);
  border-radius: 999px; font-size: 0.8rem; margin: 0 0.4rem 0.4rem 0; color: var(--bone); }

/* ---------- native widgets ---------- */
[data-testid="stFileUploaderDropzone"] { background: var(--panel); border: 1px dashed #3A4656;
  border-radius: 0.5rem; padding: 1.2rem; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--brass); }

[data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--line); }
[data-baseweb="tab"] { padding-left: 0; padding-right: 0; color: var(--mute); }
[data-baseweb="tab"][aria-selected="true"] { color: var(--bone); }
[data-baseweb="tab-highlight"] { background-color: var(--brass) !important; height: 2px; }
[data-baseweb="tab-border"] { display: none; }

[data-testid="stMetric"] { background: transparent; border-left: 2px solid var(--line);
  padding: 0.1rem 0 0.1rem 0.9rem; }
[data-testid="stMetricLabel"] { color: var(--mute); }
[data-testid="stMetricValue"] { font-weight: 600; letter-spacing: -0.01em; }

[data-testid="stBaseButton-primary"], .stDownloadButton button {
  background: var(--brass); color: #14181E; border: none; font-weight: 600;
  transition: filter 0.15s ease; }
[data-testid="stBaseButton-primary"]:hover, .stDownloadButton button:hover { filter: brightness(1.08); color: #14181E; }

[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 0.375rem; background: transparent; }
[data-testid="stTable"] table { border-collapse: collapse; width: 100%; }
[data-testid="stTable"] th { color: var(--mute); font-weight: 500; border-bottom: 1px solid var(--line); }
[data-testid="stTable"] td { border-bottom: 1px solid var(--line); }
[data-testid="stImage"] img { border-radius: 0.375rem; }
h2, h3 { letter-spacing: -0.01em; }
</style>
"""


def esc(value: Any) -> str:
    """HTML-escape any value before placing it in raw HTML."""
    return html.escape(str(value))


def verdict_banner(title: str, body: str, color: str) -> str:
    return (
        f'<div class="sp-verdict" style="border-color:{color};">'
        f'<p class="sp-v-title" style="color:{color};">{esc(title)}</p>'
        f'<p class="sp-v-body">{esc(body)}</p></div>'
    )


def ledger_html(rows: list, compact: bool = False) -> str:
    """rows: list of (label, status_key_or_None, text). compact=True for narrow spaces."""
    parts = ['<div class="sp-ledger sp-compact">' if compact else '<div class="sp-ledger">']
    for label, status, text in rows:
        dot = ""
        if status:
            dot = f'<i class="sp-dot" style="background:{STATUS_COLORS.get(status, STATUS_COLORS["na"])};"></i>'
        parts.append(
            f'<div class="sp-row"><div class="sp-row-label">{esc(label)}</div>'
            f'<div class="sp-row-val">{dot}{esc(text)}</div></div>'
        )
    parts.append("</div>")
    return "".join(parts)


def hash_block(digest: str) -> str:
    """Two lines of four 8-character groups, for reading and visual comparison."""
    groups = [digest[i : i + 8] for i in range(0, len(digest), 8)]
    lines = [" ".join(groups[i : i + 4]) for i in range(0, len(groups), 4)]
    return "<br>".join(esc(line) for line in lines)


def format_metric(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def build_findings(jpeg_info, heatmap_info, stat_info, lr_info) -> list:
    """Plain-language summary rows for the exhibit sheet. Never states an exhibit is 'clean'."""
    rows = [("File integrity", "ok", "SHA-256 recorded from the uploaded bytes")]

    if jpeg_info.get("is_jpeg"):
        n = len(jpeg_info.get("anomalies", []))
        rows.append(
            ("JPEG structure", "ok", "No structural anomalies")
            if n == 0
            else ("JPEG structure", "alert", f"{n} structural anomal{'y' if n == 1 else 'ies'} found")
        )
    else:
        rows.append(("JPEG structure", "na", "Not a JPEG file"))

    if heatmap_info.get("readable"):
        sus = heatmap_info.get("suspicious_block_count", 0)
        total = heatmap_info.get("total_blocks", 0)
        rows.append(("Block analysis", "info", f"{sus:,} of {total:,} blocks above z = 2.5"))
    else:
        rows.append(("Block analysis", "na", "Could not be computed"))

    if not stat_info.get("readable"):
        rows.append(("Screening tests", "na", "Could not be run"))
    elif stat_info.get("plausibility_warning"):
        rows.append(("Screening tests", "caution", "Inconclusive: image looks synthetic"))
    elif stat_info.get("any_elevated"):
        rows.append(("Screening tests", "caution", "Elevated indicator, needs examination"))
    elif any(t.get("applicable") for t in stat_info.get("tests", [])):
        rows.append(("Screening tests", "info", "No elevated indicators (does not exclude hidden content)"))
    else:
        rows.append(("Screening tests", "na", "No test applies to this format"))

    if lr_info.get("reliable"):
        rows.append(("Likelihood ratio", "ok", f"LR = {lr_info.get('lr_value')}"))
    else:
        rows.append(("Likelihood ratio", "alert", "Not reliable, no value reported"))
    return rows


@st.cache_resource(show_spinner="Fetching model files...")
def fetch_model_files() -> list:
    """Download missing production model files once per server process, verifying SHA-256."""
    return ensure_model_files(PROD_MODEL_DIR, MODEL_MANIFEST)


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
    page_title="StegoProof",
    page_icon="🔍",
    layout="wide",
)
st.html(CUSTOM_CSS)

st.html(
    '<div class="sp-mast"><div class="sp-brand">StegoProof</div>'
    f'<div class="sp-sub">Forensic image steganalysis, version {esc(__version__)}</div></div>'
    '<div class="sp-scope"><b>Forensic reporting scope.</b> StegoProof produces a technical forensic '
    "support document, <b>not</b> a legal certificate, to support Section 63(4) certification under the "
    "Bharatiya Sakshya Adhiniyam (BSA), 2023 when executed by an authorized signatory.</div>"
)

with st.sidebar:
    st.header("Analysis settings")
    block_size = st.selectbox(
        "Heatmap block size (px)",
        options=[8, 16, 32],
        index=1,
        help="Grid block dimensions for high-pass residual and LSB transition analysis.",
    )
    overlay_alpha = st.slider(
        "Heatmap overlay opacity",
        min_value=0.20,
        max_value=0.80,
        value=0.48,
        step=0.04,
    )
    st.divider()
    st.subheader("Channel simulation")
    tier_key = st.selectbox(
        "Exhibit channel condition",
        options=list(RECOMPRESSION_TIERS.keys()),
        format_func=lambda k: RECOMPRESSION_TIERS[k]["label"],
        help="Simulate social-app resize/recompression to observe calibration reliability degradation.",
    )
    st.divider()
    fetch_results = fetch_model_files()
    ckpt_exists = DEFAULT_CKPT_PATH.is_file()
    cal_exists = DEFAULT_CAL_JSON.is_file()
    st.subheader("Pipeline status")
    status_rows = [
        ("Deterministic core", "ok", "Active"),
        (
            "StegoNet checkpoint",
            "ok" if ckpt_exists else "caution",
            "Loaded" if ckpt_exists else "Missing: models/production/stegonet_best.pt",
        ),
        (
            "LR calibrator",
            "ok" if cal_exists else "caution",
            "Loaded" if cal_exists else "Missing: models/production/calibrator.json",
        ),
    ]
    if not fetch_results:
        status_rows.append(("Model download", "na", "No model files published in model_manifest.json"))
    for res in fetch_results:
        status_rows.append((res["name"], FETCH_STATUS_LEVEL[res["status"]], res["detail"]))
    st.html(ledger_html(status_rows, compact=True))

uploaded_file = st.file_uploader(
    "Upload an image exhibit (JPEG, PNG, BMP, TIFF or WebP)",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
)

if uploaded_file is None:
    st.html(
        '<div class="sp-empty-title">Examine an image exhibit</div>'
        '<div class="sp-empty-lead">StegoProof records the SHA-256 hash of your file first, '
        "then runs these checks and states how far each one can be relied on.</div>"
        + ledger_html(
            [
                ("File integrity", None, "SHA-256 and an IST timestamp, taken from the uploaded bytes before anything else."),
                ("Metadata and structure", None, "EXIF and GPS data, JPEG quantization tables, bytes after the end marker, embedded file signatures."),
                ("Block analysis", None, "Where in the image local residual statistics differ from the rest."),
                ("Screening tests", None, "Chi-square, RS and approximate DCT tests, each with its limits stated."),
                ("Likelihood ratio", None, "A calibrated LR when the detector passes validation. Otherwise a clear 'not reliable'."),
            ]
        )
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
        f"**Simulated channel degradation is active.** {tier_cfg['description']} "
        "The SHA-256 is computed on the unmodified uploaded exhibit; structural and ML checks "
        "reflect the simulated degraded stream."
    )

with st.spinner("Running deterministic and calibrated forensic analysis..."):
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
        stat_info=stat_info,
    )

# ------------------------------------------------------------ exhibit sheet
size_text = f"{hash_info['size_bytes']:,} bytes" if isinstance(hash_info.get("size_bytes"), int) else "size unknown"
st.html(
    '<div class="sp-sheet"><div>'
    f'<div class="sp-fname">{esc(hash_info["file_name"])}</div>'
    f'<div class="sp-meta">{esc(size_text)}, hashed {esc(hash_info["date_ist"])} {esc(hash_info["time_ist"])} IST</div>'
    f'<div class="sp-hash">{hash_block(str(hash_info["sha256"]))}</div>'
    '<div class="sp-hashcap">SHA-256 of the uploaded bytes</div></div>'
    "<div>" + ledger_html(build_findings(jpeg_info, heatmap_info, stat_info, lr_info)) + "</div></div>"
)

st.download_button(
    label="Download support document (PDF)",
    data=pdf_bytes,
    file_name=f"StegoProof_Support_{Path(file_name).stem}.pdf",
    mime="application/pdf",
    type="primary",
)

tab_integrity, tab_jpeg, tab_heatmap, tab_stats, tab_lr = st.tabs(
    ["Integrity and metadata", "JPEG structure", "Block heatmap", "Screening tests", "Likelihood ratio"]
)

# --------------------------------------------------------------- Integrity
with tab_integrity:
    st.subheader("Hash and timestamp")
    st.code(hash_info["sha256"], language="text")  # copy button for the exhibit log
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Exhibit**")
        st.html(
            ledger_html(
                [
                    ("File name", None, hash_info["file_name"]),
                    ("Algorithm", None, hash_info["algorithm"]),
                    ("IST timestamp", None, f"{hash_info['date_ist']} {hash_info['time_ist']}"),
                ],
                compact=True,
            )
        )
    with c2:
        st.markdown("**Image properties**")
        if meta_info.get("readable"):
            st.html(
                ledger_html(
                    [
                        ("Format and mode", None, f"{meta_info.get('format')} / {meta_info.get('mode')}"),
                        ("Resolution", None, f"{meta_info.get('width')} x {meta_info.get('height')} px"),
                        ("EXIF present", None, "Yes" if meta_info.get("has_exif") else "No"),
                        ("GPS present", None, "Yes" if meta_info.get("gps_present") else "No"),
                    ],
                    compact=True,
                )
            )
        else:
            st.error(meta_info.get("error", "Unable to read image metadata."))

    if meta_info.get("readable") and meta_info.get("exif"):
        with st.expander("EXIF tags"):
            st.json(meta_info["exif"])
    if meta_info.get("gps_present"):
        with st.expander("GPS metadata"):
            st.json(meta_info["gps"])

# --------------------------------------------------------------- JPEG structure
with tab_jpeg:
    st.subheader("Markers, quantization tables and appended data")
    if not jpeg_info.get("is_jpeg"):
        st.warning(jpeg_info.get("error", "Not a JPEG stream; DQT/EOI checks skipped."))
    else:
        anomalies = jpeg_info.get("anomalies", [])
        if anomalies:
            for item in anomalies:
                st.error(item)
        else:
            st.html(
                verdict_banner(
                    "No structural anomalies",
                    "Valid SOI and EOI markers, zero trailing bytes, standard quantization tables present.",
                    STATUS_COLORS["ok"],
                )
            )

        with st.container(key="jpeg_kpis"):
            j1, j2, j3 = st.columns(3)
            j1.metric("EOI offset (0xFFD9)", jpeg_info.get("eoi_offset") if jpeg_info.get("eoi_found") else "Missing")
            j2.metric("Trailing bytes after EOI", jpeg_info.get("trailing_bytes_count", 0))
            j3.metric("Quantization tables", jpeg_info.get("quantization_table_count", 0))

        if jpeg_info.get("trailing_preview_hex"):
            st.write("**Trailing bytes, first 32 as hex:**")
            st.code(jpeg_info["trailing_preview_hex"], language="text")

        if jpeg_info.get("embedded_signatures"):
            st.subheader("Embedded file signatures")
            st.table(jpeg_info["embedded_signatures"])

        if jpeg_info.get("quantization_tables"):
            st.subheader("Quantization tables")
            q_summary = [
                {
                    "Table ID": t["table_id"],
                    "Precision (bits)": t["precision_bits"],
                    "Min": t["min_val"],
                    "Max": t["max_val"],
                    "Mean": t["mean_val"],
                    "All ones": t["all_ones"],
                }
                for t in jpeg_info["quantization_tables"]
            ]
            st.table(q_summary)

# --------------------------------------------------------------- Heatmap
with tab_heatmap:
    st.subheader("High-pass residual and LSB transition heatmap")
    if not heatmap_info.get("readable"):
        st.error(heatmap_info.get("error", "Could not compute heatmap."))
    else:
        col_orig, col_heat = st.columns(2)
        with col_orig:
            st.image(working_bytes, caption="Analyzed image stream", width="stretch")
        with col_heat:
            st.image(
                heatmap_info["heatmap_png_bytes"],
                caption=f"Anomaly overlay, {heatmap_info['grid_rows']} x {heatmap_info['grid_cols']} blocks",
                width="stretch",
            )

        st.html(
            f'<span class="sp-chip">Max z-score <b>{esc(heatmap_info["max_anomaly_z_score"])}</b></span>'
            f'<span class="sp-chip">Mean z-score <b>{esc(heatmap_info["mean_anomaly_z_score"])}</b></span>'
            f'<span class="sp-chip">Blocks with z &ge; 2.5: '
            f'<b>{esc(heatmap_info["suspicious_block_count"])}</b></span>'
        )
        if heatmap_info.get("top_suspicious_blocks"):
            st.subheader("Most deviating blocks")
            st.table(heatmap_info["top_suspicious_blocks"])

# --------------------------------------------------------------- Screening tests
with tab_stats:
    st.subheader("Classical statistical screening tests")
    if not stat_info.get("readable"):
        st.error(stat_info.get("error", "Statistical tests could not be run."))
    else:
        if stat_info.get("plausibility_warning"):
            st.html(
                verdict_banner(
                    "Pixel-domain results are inconclusive for this image",
                    stat_info["plausibility_warning"],
                    STATUS_COLORS["caution"],
                )
            )
        elif stat_info.get("any_elevated"):
            st.html(verdict_banner("Elevated indicator found", stat_info["summary"], STATUS_COLORS["caution"]))
        else:
            st.html(verdict_banner("No elevated indicators", stat_info["summary"], STATUS_COLORS["info"]))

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

        with st.expander("Limits of these tests (read before relying on them)"):
            for item in stat_info.get("limitations", []):
                st.markdown(f"- {item}")

# --------------------------------------------------------------- Likelihood ratio
with tab_lr:
    st.subheader("Calibrated likelihood ratio and reliability audit")

    if lr_info.get("reliable"):
        st.html(
            verdict_banner(
                f"{lr_info['status']}",
                str(lr_info.get("verbal_scale", "")) or "The calibrated LR passed the reliability checks.",
                STATUS_COLORS["ok"],
            )
        )
        c_lr1, c_lr2, c_lr3 = st.columns(3)
        c_lr1.metric("Calibrated likelihood ratio", lr_info["lr_value"])
        c_lr2.metric("log10(LR)", lr_info["log10_lr"])
        c_lr3.metric("Raw StegoNet logit s(x)", lr_info.get("raw_logit", "N/A"))
    else:
        st.html(
            verdict_banner(
                "LR not reliable",
                "No weight-of-evidence value is reported for this exhibit. "
                + str(lr_info.get("reliability_note", "")),
                STATUS_COLORS["alert"],
            )
        )
        if lr_info.get("raw_logit") is not None:
            st.caption(
                f"Raw detector logit s(x) = {lr_info['raw_logit']} "
                "(shown for the record only; suppressed from LR conversion and not a probability)."
            )

    vm = lr_info.get("validation_metrics")
    if vm:
        st.subheader("Held-out validation metrics")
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
        st.subheader("Validation Tippett plot")
        st.image(tippett_png_bytes, width="content")
