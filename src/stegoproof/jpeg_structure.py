"""Deterministic JPEG structure and forensic anomaly checks for StegoProof."""

from pathlib import Path
from typing import Any, Dict, List, Union

SOI_MARKER = b"\xff\xd8"
EOI_MARKER = b"\xff\xd9"

# Common embedded file magic signatures (signature_bytes: label)
EMBEDDED_SIGNATURES = {
    b"PK\x03\x04": "ZIP / Office / APK Archive",
    b"PK\x05\x06": "ZIP Archive (Empty)",
    b"Rar!\x1a\x07": "RAR Archive",
    b"7z\xbc\xaf\x27\x1c": "7-Zip Archive",
    b"\x1f\x8b\x08": "GZIP Compressed Data",
    b"%PDF-": "PDF Document",
    b"\x89PNG\r\n\x1a\n": "PNG Image",
    b"GIF87a": "GIF87a Image",
    b"GIF89a": "GIF89a Image",
    b"MZ": "Windows PE / Executable (MZ)",
    b"\x7fELF": "Linux ELF Executable",
    b"OggS": "Ogg Audio/Media Container",
    b"fLaC": "FLAC Audio",
}


def _parse_quantization_tables(data: bytes) -> List[Dict[str, Any]]:
    """Parse JPEG DQT (0xFFDB) segments to inspect quantization tables."""
    tables: List[Dict[str, Any]] = []
    pos = 2  # Skip SOI (0xFFD8)
    length = len(data)

    while pos + 4 <= length:
        if data[pos] != 0xFF:
            pos += 1
            continue

        # Skip fill 0xFF bytes
        while pos < length and data[pos] == 0xFF:
            pos += 1
        if pos >= length:
            break

        marker = data[pos]
        pos += 1

        # Markers without payload: TEM (0x01), RST0-RST7 (0xD0-0xD7), SOI (0xD8), EOI (0xD9)
        if marker in (0x01, 0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            if marker == 0xD9:
                break
            continue

        # Start of Scan (SOS 0xDA): entropy-coded data follows until next marker
        if marker == 0xDA:
            break

        if pos + 2 > length:
            break
        seg_len = int.from_bytes(data[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > length:
            break

        seg_data = data[pos + 2 : pos + seg_len]
        pos += seg_len

        # 0xDB is Define Quantization Table (DQT)
        if marker == 0xDB:
            idx = 0
            while idx < len(seg_data):
                pq_tq = seg_data[idx]
                precision = (pq_tq >> 4) & 0x0F  # 0 = 8-bit, 1 = 16-bit
                table_id = pq_tq & 0x0F
                idx += 1

                entry_size = 2 if precision == 1 else 1
                byte_count = 64 * entry_size
                if idx + byte_count > len(seg_data):
                    break

                raw_vals = seg_data[idx : idx + byte_count]
                idx += byte_count

                if entry_size == 1:
                    vals = list(raw_vals)
                else:
                    vals = [
                        int.from_bytes(raw_vals[i : i + 2], "big")
                        for i in range(0, byte_count, 2)
                    ]

                tables.append(
                    {
                        "table_id": table_id,
                        "precision_bits": 16 if precision == 1 else 8,
                        "min_val": min(vals) if vals else None,
                        "max_val": max(vals) if vals else None,
                        "mean_val": round(sum(vals) / len(vals), 2) if vals else None,
                        "all_ones": all(v == 1 for v in vals),
                        "values": vals,
                    }
                )

    return tables


def _scan_embedded_signatures(data: bytes, eoi_end: int) -> List[Dict[str, Any]]:
    """Scan bytes after SOI for embedded file magic signatures."""
    findings: List[Dict[str, Any]] = []
    # Start scanning after SOI (offset 2) so the file's own header is not flagged
    search_start = 2

    for sig, label in EMBEDDED_SIGNATURES.items():
        offset = data.find(sig, search_start)
        while offset != -1:
            # Skip short 2-byte 'MZ' hits inside compressed entropy streams before EOI
            # unless they appear after EOI where overlay payloads live
            if sig == b"MZ" and (eoi_end == -1 or offset < eoi_end):
                offset = data.find(sig, offset + 1)
                continue

            findings.append(
                {
                    "signature_hex": sig.hex(),
                    "file_type": label,
                    "offset": offset,
                    "after_eoi": bool(eoi_end != -1 and offset >= eoi_end),
                }
            )
            offset = data.find(sig, offset + 1)

    findings.sort(key=lambda item: item["offset"])
    return findings


def analyze_jpeg_bytes(data: bytes, file_name: str = "memory_buffer") -> Dict[str, Any]:
    """Run deterministic JPEG structural forensic checks on raw bytes."""
    total_bytes = len(data)
    if total_bytes < 4 or not data.startswith(SOI_MARKER):
        return {
            "is_jpeg": False,
            "file_name": file_name,
            "total_bytes": total_bytes,
            "error": "File does not start with JPEG SOI marker (0xFFD8).",
            "eoi_found": False,
            "eoi_offset": None,
            "trailing_bytes_count": 0,
            "has_trailing_data": False,
            "trailing_preview_hex": None,
            "quantization_table_count": 0,
            "quantization_tables": [],
            "embedded_signatures": [],
            "anomalies": [],
        }

    # Find last EOI marker (0xFFD9)
    last_eoi = data.rfind(EOI_MARKER)
    eoi_found = last_eoi != -1
    eoi_end = last_eoi + 2 if eoi_found else -1
    trailing_bytes = data[eoi_end:] if eoi_found else b""
    trailing_count = len(trailing_bytes)

    qtables = _parse_quantization_tables(data)
    embedded = _scan_embedded_signatures(data, eoi_end)

    anomalies: List[str] = []
    if not eoi_found:
        anomalies.append("Missing JPEG End-of-Image (0xFFD9) marker (truncated or malformed stream).")
    if trailing_count > 0:
        anomalies.append(
            f"Found {trailing_count} trailing byte(s) appended after EOI marker (0xFFD9)."
        )
    if not qtables:
        anomalies.append("No JPEG Quantization Tables (DQT 0xFFDB) parsed before Start of Scan.")
    if any(t["all_ones"] for t in qtables):
        anomalies.append(
            "Quantization table with all-1s detected (lossless/near-lossless re-save or synthetic manipulation indicator)."
        )
    for hit in embedded:
        loc = "after EOI" if hit["after_eoi"] else "inside JPEG stream"
        anomalies.append(
            f"Embedded signature '{hit['file_type']}' detected {loc} at byte offset {hit['offset']}."
        )

    return {
        "is_jpeg": True,
        "file_name": file_name,
        "total_bytes": total_bytes,
        "eoi_found": eoi_found,
        "eoi_offset": last_eoi if eoi_found else None,
        "trailing_bytes_count": trailing_count,
        "has_trailing_data": trailing_count > 0,
        "trailing_preview_hex": trailing_bytes[:32].hex() if trailing_count > 0 else None,
        "quantization_table_count": len(qtables),
        "quantization_tables": qtables,
        "embedded_signatures": embedded,
        "anomalies": anomalies,
    }


def analyze_jpeg_file(path: Union[str, Path]) -> Dict[str, Any]:
    """Read a file from disk and run deterministic JPEG structure checks."""
    file_path = Path(path)
    if not file_path.is_file():
        return {
            "is_jpeg": False,
            "file_name": file_path.name,
            "total_bytes": 0,
            "error": f"File not found: {file_path}",
            "eoi_found": False,
            "eoi_offset": None,
            "trailing_bytes_count": 0,
            "has_trailing_data": False,
            "trailing_preview_hex": None,
            "quantization_table_count": 0,
            "quantization_tables": [],
            "embedded_signatures": [],
            "anomalies": [],
        }

    raw = file_path.read_bytes()
    return analyze_jpeg_bytes(raw, file_name=file_path.name)
