"""Evidence hashing for StegoProof.

Computes SHA-256 hashes of evidence files and builds a small, consistent
hash report (algorithm, size, IST timestamp, tool name and version).
"""

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

TOOL_NAME = "StegoProof"
TOOL_VERSION = "0.1.0"
ALGORITHM = "SHA-256"
CHUNK_SIZE = 1024 * 1024  # read big files 1 MB at a time

IST = timezone(timedelta(hours=5, minutes=30))


def sha256_file(path):
    """Return the SHA-256 hex digest of a file, read in chunks."""
    path = Path(path)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    """Return the SHA-256 hex digest of bytes (for uploaded files)."""
    return hashlib.sha256(data).hexdigest()


def ist_now():
    """Return (date as DD/MM/YYYY, time as HH:MM:SS in 24-hour IST)."""
    now = datetime.now(IST)
    return now.strftime("%d/%m/%Y"), now.strftime("%H:%M:%S")


def _report(file_name, size_bytes, digest):
    date_ist, time_ist = ist_now()
    return {
        "file_name": file_name,
        "size_bytes": size_bytes,
        "algorithm": ALGORITHM,
        "sha256": digest,
        "date_ist": date_ist,
        "time_ist": time_ist,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
    }


def hash_report_for_file(path):
    """Build a hash report for a file on disk."""
    path = Path(path)
    return _report(path.name, path.stat().st_size, sha256_file(path))


def hash_report_for_bytes(data, file_name):
    """Build a hash report for uploaded bytes."""
    return _report(file_name, len(data), sha256_bytes(data))
