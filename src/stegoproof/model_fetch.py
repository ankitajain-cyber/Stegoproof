"""Fetch production model files at startup and verify them against a committed manifest.

The trained checkpoint and calibrator are not stored in git (``models/`` is ignored).
``model_manifest.json`` at the repository root lists each file with its SHA-256 and the
URL prefix it is published under (by default a GitHub Release). Missing files are
downloaded; every file, downloaded or already present, is checked against its digest.
A download whose digest does not match is discarded, so the app never loads a model
file that differs from the one recorded in the repository.
"""

import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Union

URL_ENV_VAR = "STEGOPROOF_MODEL_URL"
DOWNLOAD_TIMEOUT_S = 60
CHUNK = 1 << 20


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(manifest_path: Union[str, Path]) -> Dict[str, Any]:
    """Read the manifest; a missing file means nothing has been published yet."""
    path = Path(manifest_path)
    if not path.is_file():
        return {"release_url": "", "files": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("release_url", "")
    data.setdefault("files", {})
    return data


def _download(url: str, dest: Path, expected_sha256: str) -> None:
    """Download url to dest atomically; raise ValueError if the digest does not match."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as resp:
            for block in iter(lambda: resp.read(CHUNK), b""):
                digest.update(block)
                out.write(block)
        actual = digest.hexdigest()
        if actual != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha256[:12]}..., got {actual[:12]}...")
        tmp.chmod(0o644)  # mkstemp creates 0600; model files are not secret
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def ensure_model_files(
    dest_dir: Union[str, Path],
    manifest_path: Union[str, Path],
) -> List[Dict[str, str]]:
    """Make sure every file in the manifest is present in dest_dir and matches its SHA-256.

    Returns one entry per manifest file: ``name``, ``status`` and ``detail``. Status is
    ``verified`` (present and matching), ``downloaded`` (fetched and matching),
    ``mismatch`` (a local copy exists but differs from the manifest; it is left in place
    because it may be a deliberately retrained model) or ``failed`` (not available).
    Never raises for network or integrity problems; they are reported in the result.
    """
    dest = Path(dest_dir)
    manifest = load_manifest(manifest_path)
    base_url = (os.environ.get(URL_ENV_VAR) or manifest["release_url"]).rstrip("/")
    results: List[Dict[str, str]] = []

    for name, expected in manifest["files"].items():
        target = dest / name
        if target.is_file():
            if _sha256_file(target) == expected.lower():
                results.append({"name": name, "status": "verified", "detail": "Matches published SHA-256"})
            else:
                results.append(
                    {"name": name, "status": "mismatch", "detail": "Local copy differs from published SHA-256"}
                )
            continue
        if not base_url:
            results.append({"name": name, "status": "failed", "detail": "No download URL configured"})
            continue
        try:
            _download(f"{base_url}/{name}", target, expected)
            results.append({"name": name, "status": "downloaded", "detail": "Downloaded, SHA-256 verified"})
        except Exception as exc:  # network errors, HTTP errors, digest mismatch
            results.append({"name": name, "status": "failed", "detail": f"Download failed: {exc}"})
    return results
