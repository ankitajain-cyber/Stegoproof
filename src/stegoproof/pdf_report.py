"""ReportLab PDF technical support document generator for StegoProof."""

import html
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, Union

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _kv_table(rows: list, col_widths=(55 * mm, 120 * mm)) -> Table:
    """Create a clean, wrapped key-value ReportLab table."""
    styles = getSampleStyleSheet()
    key_style = ParagraphStyle(
        "StegoKey",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#1E293B"),
    )
    val_style = ParagraphStyle(
        "StegoVal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#0F172A"),
    )

    formatted_rows = [
        [Paragraph(str(k), key_style), Paragraph(str(v), val_style)]
        for k, v in rows
    ]
    tbl = Table(formatted_rows, colWidths=list(col_widths))
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (1, 0), (1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _stat_value_text(test: Dict[str, Any], plausibility_warning: Optional[str]) -> str:
    """One-line value text for a statistical screening test row (HTML-escaped)."""
    indicator = str(test.get("indicator", "-"))
    if indicator == "inconclusive" and plausibility_warning:
        value = "value withheld (inconclusive)"
    elif test.get("p_embedding") is not None:
        value = f"p(embedding) = {test['p_embedding']}"
    elif test.get("estimated_rate") is not None:
        value = f"estimated rate = {test['estimated_rate']}"
    else:
        value = "no value"
    note = str(test.get("note", ""))
    text = f"<b>{html.escape(indicator.upper())}</b> - {html.escape(value)}"
    if note:
        text += f"<br/><i>{html.escape(note)}</i>"
    return text


def build_support_pdf_bytes(
    hash_info: Dict[str, Any],
    metadata_info: Dict[str, Any],
    jpeg_info: Optional[Dict[str, Any]] = None,
    heatmap_info: Optional[Dict[str, Any]] = None,
    lr_info: Optional[Dict[str, Any]] = None,
    tippett_png_bytes: Optional[bytes] = None,
    stat_info: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Generate a forensic analysis support PDF as raw bytes."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=17 * mm,
        rightMargin=17 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"StegoProof Technical Support Document - {hash_info.get('file_name', 'Exhibit')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "StegoTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "StegoSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#991B1B"),
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "StegoH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "StegoBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4,
    )

    story = []

    # Header & Legal Status Notice
    story.append(Paragraph("StegoProof — Digital Image Steganalysis Support Document", title_style))
    story.append(
        Paragraph(
            "IMPORTANT NOTICE: This is a technical forensic support document, NOT a legal certificate. "
            "It provides cryptographic integrity and deterministic/statistical findings to support "
            "Section 63(4) certification under the Bharatiya Sakshya Adhiniyam (BSA), 2023 when executed "
            "and signed by an authorized person.",
            subtitle_style,
        )
    )

    # 1. Exhibit Integrity & Provenance
    story.append(Paragraph("1. Exhibit Identification & Cryptographic Integrity", h2_style))
    integrity_rows = [
        ("Exhibit File Name", hash_info.get("file_name", "N/A")),
        ("File Size (Bytes)", f"{hash_info.get('size_bytes', 'N/A'):,}" if isinstance(hash_info.get("size_bytes"), int) else str(hash_info.get("size_bytes", "N/A"))),
        ("Hash Algorithm", hash_info.get("algorithm", "SHA-256")),
        ("Cryptographic Digest", f"<font name='Courier' size='8'>{hash_info.get('sha256', 'N/A')}</font>"),
        ("Timestamp (IST)", f"{hash_info.get('date_ist', 'N/A')} at {hash_info.get('time_ist', 'N/A')} IST"),
        ("Analysis Tool & Version", f"{hash_info.get('tool', 'StegoProof')} v{hash_info.get('tool_version', '0.1.0')}"),
    ]
    story.append(_kv_table(integrity_rows))

    # 2. Image Properties & Metadata
    story.append(Paragraph("2. Image Format & EXIF / Metadata Inspection", h2_style))
    if metadata_info.get("readable"):
        exif_dict = metadata_info.get("exif") or {}
        exif_preview = (
            ", ".join(f"{k}: {v}" for k, v in list(exif_dict.items())[:8])
            if exif_dict
            else "No EXIF tags present"
        )
        meta_rows = [
            ("Container Format / Mode", f"{metadata_info.get('format', 'Unknown')} ({metadata_info.get('mode', 'Unknown')})"),
            ("Pixel Dimensions", f"{metadata_info.get('width', '?')} x {metadata_info.get('height', '?')} px"),
            ("EXIF Metadata Present", "Yes" if metadata_info.get("has_exif") else "No"),
            ("Extracted EXIF Summary", exif_preview),
            ("GPS Coordinates Present", "Yes" if metadata_info.get("gps_present") else "No"),
            ("ICC Color Profile", "Present" if metadata_info.get("has_icc_profile") else "Absent"),
            ("JPEG Comment (COM)", metadata_info.get("jpeg_comment") or "None"),
        ]
    else:
        meta_rows = [("Metadata Status", f"Unreadable: {metadata_info.get('error', 'Unknown error')}")]
    story.append(_kv_table(meta_rows))

    # 3. Deterministic JPEG Structure Checks
    story.append(Paragraph("3. Deterministic JPEG Structure & Signature Checks", h2_style))
    if jpeg_info and jpeg_info.get("is_jpeg"):
        anomalies = jpeg_info.get("anomalies") or []
        anomaly_text = "<br/>".join(f"- {a}" for a in anomalies) if anomalies else "No structural JPEG anomalies detected."
        sig_hits = jpeg_info.get("embedded_signatures") or []
        sig_text = (
            ", ".join(f"{s['file_type']} (offset {s['offset']})" for s in sig_hits)
            if sig_hits
            else "None detected"
        )
        jpeg_rows = [
            ("EOI Marker (0xFFD9)", f"Found at byte offset {jpeg_info.get('eoi_offset')}" if jpeg_info.get("eoi_found") else "Missing"),
            ("Trailing Bytes After EOI", str(jpeg_info.get("trailing_bytes_count", 0))),
            ("Quantization Tables (DQT)", str(jpeg_info.get("quantization_table_count", 0))),
            ("Embedded File Signatures", sig_text),
            ("Structural Findings", anomaly_text),
        ]
    else:
        reason = jpeg_info.get("error", "Non-JPEG container; JPEG-specific DQT/EOI checks skipped.") if jpeg_info else "Not evaluated."
        jpeg_rows = [("JPEG Structure Check", reason)]
    story.append(_kv_table(jpeg_rows))

    # 4. Block-Wise Statistical Heatmap
    story.append(Paragraph("4. Block-Wise Statistical Residual & LSB Anomaly Analysis", h2_style))
    if heatmap_info and heatmap_info.get("readable"):
        hm_rows = [
            ("Analysis Grid", f"{heatmap_info.get('grid_rows')} x {heatmap_info.get('grid_cols')} blocks ({heatmap_info.get('block_size')}x{heatmap_info.get('block_size')} px each)"),
            ("Suspicious Blocks (z >= 2.5)", f"{heatmap_info.get('suspicious_block_count', 0)} / {heatmap_info.get('total_blocks', 0)}"),
            ("Max / Mean Anomaly z-Score", f"{heatmap_info.get('max_anomaly_z_score', 0.0)} / {heatmap_info.get('mean_anomaly_z_score', 0.0)}"),
        ]
        story.append(_kv_table(hm_rows))
        png_data = heatmap_info.get("heatmap_png_bytes")
        if png_data:
            story.append(Spacer(1, 5))
            img_stream = BytesIO(png_data)
            rl_img = RLImage(img_stream, width=85 * mm, height=60 * mm, kind="proportional")
            story.append(rl_img)
            story.append(
                Paragraph(
                    "<i>Figure 1: Block-wise high-pass residual &amp; LSB transition anomaly overlay (blue = baseline, amber/red = elevated local deviation).</i>",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("Block-wise heatmap unavailable for this file.", body_style))

    # 5. Classical Statistical Screening Tests
    story.append(Paragraph("5. Classical Statistical Screening Tests", h2_style))
    if stat_info is None:
        story.append(Paragraph("Statistical screening tests were not run for this exhibit.", body_style))
    elif not stat_info.get("readable"):
        story.append(
            Paragraph(
                f"Statistical screening could not be completed: {html.escape(str(stat_info.get('error', 'Unknown error')))}",
                body_style,
            )
        )
    else:
        plausibility = stat_info.get("plausibility_warning")
        stat_rows = [("Exhibit Format Tested", html.escape(str(stat_info.get("format", "unknown"))))]
        for test in stat_info.get("tests", []):
            stat_rows.append((html.escape(str(test.get("name", "Test"))), _stat_value_text(test, plausibility)))
        stat_rows.append(("Overall Screening Summary", html.escape(str(stat_info.get("summary", "")))))
        if plausibility:
            stat_rows.append(("Image Suitability Warning", html.escape(str(plausibility))))
        unusable = stat_info.get("unusable_channel_results", 0)
        if unusable:
            stat_rows.append(("Unusable Channel Results", f"{unusable} (inconclusive; not equivalent to a clean result)"))
        story.append(_kv_table(stat_rows))
        story.append(
            Paragraph(
                "<i>These are screening indicators, not proof. Limitations of the methods are listed below "
                "and in Section 7.</i>",
                body_style,
            )
        )
        for item in stat_info.get("limitations", []):
            story.append(Paragraph(f"- {html.escape(str(item))}", body_style))

    # 6. Calibrated Likelihood Ratio (LR) Evaluation
    story.append(Paragraph("6. Probabilistic Evaluation (Calibrated Likelihood Ratio)", h2_style))
    if lr_info:
        lr_rows = [
            ("Calibration Status", lr_info.get("status", "Evaluated")),
            ("Likelihood Ratio (LR)", str(lr_info.get("lr_value", "N/A"))),
            ("Log10(LR)", str(lr_info.get("log10_lr", "N/A"))),
            ("Validation Reliability", lr_info.get("reliability_note", "N/A")),
        ]
        story.append(_kv_table(lr_rows))
        if tippett_png_bytes:
            story.append(Spacer(1, 5))
            tip_img = RLImage(BytesIO(tippett_png_bytes), width=110 * mm, height=65 * mm, kind="proportional")
            story.append(tip_img)
            story.append(Paragraph("<i>Figure 2: Tippett calibration reference plot.</i>", body_style))
    else:
        story.append(
            Paragraph(
                "Calibrated LR module not attached in this deterministic-only run (Phase 1 evidence core). "
                "When active, StegoProof reports calibrated LR values or explicitly flags 'LR not reliable' "
                "under out-of-distribution recompression or cover-source mismatch.",
                body_style,
            )
        )

    # 7. Methodological Scope & Limitations
    story.append(Paragraph("7. Methodological Scope & Limitations", h2_style))
    limitations = [
        "1. Deterministic checks (SHA-256, EXIF, DQT, trailing EOI bytes, magic signatures, and block statistics) identify structural and statistical anomalies but do not by themselves recover hidden payload plaintext.",
        "2. When calibrated ML detectors are enabled, training relies on ALASKA2 subsets and simulated social-media recompression; real-world platform pipelines (e.g., WhatsApp/Telegram) and cover-source mismatches can degrade calibration (increasing Cllr_cal).",
        "3. Whenever calibration validity thresholds are exceeded, StegoProof suppresses confident probabilistic claims and reports 'LR not reliable'.",
        "4. Classical statistical screening tests (chi-square pairs, RS analysis, approximate JPEG DCT test) are screening indicators only, are weak against modern adaptive embedding, and may be inconclusive or misleading on synthetic or non-photographic images.",
    ]
    for line in limitations:
        story.append(Paragraph(line, body_style))

    doc.build(story)
    return buf.getvalue()


def save_support_pdf(
    output_path: Union[str, Path],
    hash_info: Dict[str, Any],
    metadata_info: Dict[str, Any],
    jpeg_info: Optional[Dict[str, Any]] = None,
    heatmap_info: Optional[Dict[str, Any]] = None,
    lr_info: Optional[Dict[str, Any]] = None,
    tippett_png_bytes: Optional[bytes] = None,
    stat_info: Optional[Dict[str, Any]] = None,
) -> Path:
    """Build and write the forensic support PDF to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf_bytes = build_support_pdf_bytes(
        hash_info=hash_info,
        metadata_info=metadata_info,
        jpeg_info=jpeg_info,
        heatmap_info=heatmap_info,
        lr_info=lr_info,
        tippett_png_bytes=tippett_png_bytes,
        stat_info=stat_info,
    )
    out.write_bytes(pdf_bytes)
    return out
