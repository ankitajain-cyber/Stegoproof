"""Classical statistical steganalysis screening tests (deterministic, no ML).

Implements:
  * Chi-square test on pairs of values (Westfeld & Pfitzmann) for LSB replacement
    in lossless pixel data (PNG / BMP / TIFF).
  * RS analysis (Fridrich, Goljan & Du) estimate of LSB-replacement rate in lossless
    pixel data.
  * Chi-square pairs test on approximate quantized luminance DCT coefficients of JPEGs
    (JSteg-style embedding indicator).

IMPORTANT LIMITS (these are reported to the user in the output):
  * These are SCREENING indicators, not proof. They are weak against modern adaptive
    schemes (e.g. J-UNIWARD, UERD, JMiPOD).
  * Pixel-domain tests are not valid after lossy compression, so they are marked
    "not applicable" for JPEG (and for formats that may be lossy, such as WebP).
  * JPEG DCT coefficients are APPROXIMATED by re-transforming the decoded luminance and
    re-quantizing with the file's own tables; this is not an exact coefficient read.
"""

from io import BytesIO
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
from scipy.stats import chi2 as _chi2

LOSSLESS_FORMATS = {"PNG", "BMP", "TIFF"}

CHI_P_ELEVATED = 0.95  # p(embedding) at/above this is flagged "elevated"
RS_RATE_ELEVATED = 0.10  # estimated embedding rate at/above this is flagged "elevated"
NOISE_COLOR_RATIO = 0.95  # unique-colour ratio above which an RGB image looks like random noise
NOISE_SAMPLE_PIXELS = 250_000
MIN_EXPECTED = 5.0  # pool chi-square bins with expected count below this

LIMITATIONS = [
    "Screening indicators only; they do not prove or exclude hidden content.",
    "Weak against modern adaptive embedding (e.g. J-UNIWARD, UERD, JMiPOD).",
    "RS analysis can return no usable estimate (e.g. on heavily embedded or synthetic images); such channels are shown as inconclusive, which is not the same as clean.",
    "Pixel-domain tests are not valid on lossy-compressed images; they are skipped for JPEG.",
    "JPEG DCT coefficients are approximated from decoded pixels, not read exactly from the file.",
    "The chi-square pairs test can flag clean images whose histogram is naturally smooth or was equalized by prior processing; it is informative mainly when paired values are clearly unequal in the cover.",
    "RS analysis can over-estimate on synthetic/graphic images or images whose low-order bits were already processed; treat it with care on non-photographic exhibits.",
    "Thresholds are conventional screening values and have not been validated on a case-specific population.",
]


# ----------------------------------------------------------------------------
# Chi-square pairs-of-values
# ----------------------------------------------------------------------------
def pairs_chi_square(even_counts: np.ndarray, odd_counts: np.ndarray) -> Dict[str, Any]:
    """Chi-square on (2k, 2k+1) value pairs.

    Under full LSB replacement the two counts in each pair are equalized, giving a SMALL
    chi-square. Returns p_embedding = P(chi2_df >= statistic): near 1 means the pair counts
    are as equal as full embedding would produce.
    """
    even = np.asarray(even_counts, dtype=np.float64)
    odd = np.asarray(odd_counts, dtype=np.float64)
    expected = (even + odd) / 2.0

    # Pool consecutive pairs until each pooled bin has expected >= MIN_EXPECTED.
    pooled_obs: List[float] = []
    pooled_exp: List[float] = []
    acc_obs = 0.0
    acc_exp = 0.0
    for o, e in zip(even, expected):
        acc_obs += o
        acc_exp += e
        if acc_exp >= MIN_EXPECTED:
            pooled_obs.append(acc_obs)
            pooled_exp.append(acc_exp)
            acc_obs = 0.0
            acc_exp = 0.0
    if acc_exp > 0.0 and pooled_exp:
        pooled_obs[-1] += acc_obs
        pooled_exp[-1] += acc_exp

    bins = len(pooled_exp)
    if bins < 2:
        return {"valid": False, "reason": "Too few populated value pairs for a chi-square test."}

    obs_arr = np.array(pooled_obs)
    exp_arr = np.array(pooled_exp)
    # Deviation of the even-value count from the pair mean (pooled bins keep the same logic).
    statistic = float(np.sum((obs_arr - exp_arr) ** 2 / exp_arr))
    df = bins - 1
    p_embedding = float(_chi2.sf(statistic, df))
    return {"valid": True, "statistic": statistic, "df": df, "p_embedding": p_embedding}


def chi_square_pixels(channel: np.ndarray) -> Dict[str, Any]:
    """Chi-square pairs test on a uint8 channel, on the whole stream and on prefixes."""
    flat = np.asarray(channel, dtype=np.uint8).ravel()
    results: Dict[str, Any] = {}
    for frac in (0.25, 0.5, 1.0):
        n = max(1, int(flat.size * frac))
        hist = np.bincount(flat[:n], minlength=256).astype(np.float64)
        results[f"{int(frac * 100)}%"] = pairs_chi_square(hist[0::2], hist[1::2])
    valid = [r["p_embedding"] for r in results.values() if r.get("valid")]
    return {
        "windows": results,
        "max_p_embedding": max(valid) if valid else None,
    }


# ----------------------------------------------------------------------------
# RS analysis
# ----------------------------------------------------------------------------
def _flip(x: np.ndarray, sign: int) -> np.ndarray:
    """F1: 0<->1, 2<->3 ...  F-1: -1<->0, 1<->2, ... (sign selects which)."""
    if sign == 1:
        return x ^ 1
    if sign == -1:
        return ((x + 1) ^ 1) - 1
    return x


def _rs_counts(pixels: np.ndarray, mask: np.ndarray) -> Dict[str, int]:
    n = mask.size
    usable = (pixels.size // n) * n
    groups = pixels[:usable].reshape(-1, n).astype(np.int32)

    def smoothness(g: np.ndarray) -> np.ndarray:
        return np.abs(np.diff(g, axis=1)).sum(axis=1)

    flipped = groups.copy()
    for i, m in enumerate(mask):
        flipped[:, i] = _flip(groups[:, i], int(m))

    f0 = smoothness(groups)
    f1 = smoothness(flipped)
    return {
        "R": int(np.sum(f1 > f0)),
        "S": int(np.sum(f1 < f0)),
        "N": int(groups.shape[0]),
    }


def rs_estimate(channel: np.ndarray) -> Dict[str, Any]:
    """Estimate LSB-replacement rate p (fraction of pixels carrying payload) via RS analysis."""
    pix = np.asarray(channel, dtype=np.int32).ravel()
    mask = np.array([0, 1, 1, 0])
    neg_mask = -mask
    if pix.size < 4 * 1000:
        return {"valid": False, "reason": "Image too small for a stable RS estimate."}

    def d(pixels: np.ndarray, msk: np.ndarray) -> float:
        c = _rs_counts(pixels, msk)
        return (c["R"] - c["S"]) / c["N"]

    inverted = pix ^ 1  # all LSBs flipped
    d0 = d(pix, mask)
    d1 = d(inverted, mask)
    dn0 = d(pix, neg_mask)
    dn1 = d(inverted, neg_mask)

    a = 2.0 * (d1 + d0)
    b = dn0 - dn1 - d1 - 3.0 * d0
    c = d0 - dn0

    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return {"valid": False, "reason": "Degenerate RS equation."}
        roots = [-c / b]
    else:
        disc = b * b - 4.0 * a * c
        if disc < 0:
            return {"valid": False, "reason": "RS equation has no real solution (image statistics unsuitable)."}
        sq = disc ** 0.5
        roots = [(-b + sq) / (2.0 * a), (-b - sq) / (2.0 * a)]

    x = min(roots, key=abs)
    denom = x - 0.5
    if abs(denom) < 1e-12:
        return {"valid": False, "reason": "Degenerate RS estimate."}
    p = x / denom
    # A payload fraction must lie in [0, 1]. Values well outside that range mean the image
    # violates the RS model's assumptions (e.g. synthetic/graphic content), so the estimate is
    # reported as unusable instead of being shown as a finding.
    if p < -0.25 or p > 1.25:
        return {
            "valid": False,
            "reason": f"RS estimate {p:.3f} is outside the valid 0-1 range; image statistics unsuitable.",
        }
    p = min(max(p, 0.0), 1.0)
    return {"valid": True, "estimated_rate": float(p), "raw": {"d0": d0, "d1": d1, "dn0": dn0, "dn1": dn1}}


# ----------------------------------------------------------------------------
# JPEG approximate DCT coefficients
# ----------------------------------------------------------------------------
def _dct_matrix() -> np.ndarray:
    k = np.arange(8).reshape(-1, 1)
    n = np.arange(8).reshape(1, -1)
    c = np.cos((2 * n + 1) * k * np.pi / 16.0)
    c[0, :] *= 1.0 / np.sqrt(2.0)
    return c * 0.5  # orthonormal 8-point DCT-II


_DCT = _dct_matrix()


def approx_luma_coefficients(img: Image.Image) -> Optional[np.ndarray]:
    """Approximate quantized luminance DCT coefficients, shape (n_blocks, 8, 8), or None."""
    qtables = getattr(img, "quantization", None)
    if not qtables:
        return None
    qt = np.array(qtables[0], dtype=np.float64).reshape(8, 8)
    luma = np.asarray(img.convert("L"), dtype=np.float64) - 128.0
    h8, w8 = (luma.shape[0] // 8) * 8, (luma.shape[1] // 8) * 8
    if h8 == 0 or w8 == 0:
        return None
    luma = luma[:h8, :w8]
    blocks = luma.reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    coeffs = np.einsum("ij,njk,lk->nil", _DCT, blocks, _DCT)
    return np.rint(coeffs / qt).astype(np.int32)


def jsteg_style_chi_square(coeffs: np.ndarray) -> Dict[str, Any]:
    """Chi-square pairs test on AC coefficient values, excluding 0 and 1 (JSteg skips them)."""
    ac = coeffs.reshape(-1, 64)[:, 1:].ravel()
    lo, hi = -64, 64
    ac = ac[(ac >= lo) & (ac < hi)]
    hist = np.bincount(ac - lo, minlength=hi - lo).astype(np.float64)
    even = []
    odd = []
    for v in range(lo, hi, 2):  # pairs (v, v+1) with v even
        if v in (0,) or (v + 1) in (0, 1) or v in (0, 1):
            continue
        even.append(hist[v - lo])
        odd.append(hist[v + 1 - lo])
    return pairs_chi_square(np.array(even), np.array(odd))


def noise_like_color_ratio(rgb: np.ndarray) -> float:
    """Fraction of sampled pixels with a unique RGB colour (about 1.0 for random-noise images)."""
    flat = rgb.reshape(-1, 3)[:NOISE_SAMPLE_PIXELS].astype(np.uint32)
    packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    return float(np.unique(packed).size / max(1, packed.size))


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def _indicator_from_p(p: Optional[float]) -> str:
    if p is None:
        return "inconclusive"
    return "elevated" if p >= CHI_P_ELEVATED else "no indication"


def _indicator_from_rate(rate: Optional[float]) -> str:
    if rate is None:
        return "inconclusive"
    return "elevated" if rate >= RS_RATE_ELEVATED else "no indication"


def analyze_statistical_tests_from_bytes(data: bytes, file_name: Optional[str] = None) -> Dict[str, Any]:
    """Run the screening tests appropriate to the exhibit's format."""
    try:
        img = Image.open(BytesIO(data))
        img.load()
    except Exception as exc:  # noqa: BLE001 - report any decode failure to the examiner
        return {"readable": False, "error": f"Unable to decode image: {exc}", "limitations": LIMITATIONS}

    fmt = (img.format or "").upper()
    tests: List[Dict[str, Any]] = []
    plausibility_warning: Optional[str] = None

    if fmt == "JPEG":
        tests.append(
            {
                "name": "Chi-square pairs (pixel domain)",
                "applicable": False,
                "indicator": "not applicable",
                "note": "Pixel-domain LSB tests are invalid after lossy JPEG decoding.",
            }
        )
        tests.append(
            {
                "name": "RS analysis (pixel domain)",
                "applicable": False,
                "indicator": "not applicable",
                "note": "Pixel-domain LSB tests are invalid after lossy JPEG decoding.",
            }
        )
        coeffs = approx_luma_coefficients(img)
        if coeffs is None:
            tests.append(
                {
                    "name": "DCT chi-square pairs (JSteg-style, approximate)",
                    "applicable": False,
                    "indicator": "inconclusive",
                    "note": "Quantization tables or image size unsuitable for coefficient approximation.",
                }
            )
        else:
            res = jsteg_style_chi_square(coeffs)
            if res.get("valid"):
                tests.append(
                    {
                        "name": "DCT chi-square pairs (JSteg-style, approximate)",
                        "applicable": True,
                        "statistic": round(res["statistic"], 3),
                        "df": res["df"],
                        "p_embedding": round(res["p_embedding"], 6),
                        "indicator": _indicator_from_p(res["p_embedding"]),
                        "note": "Approximate luminance coefficients; detects simple JSteg-style embedding only.",
                    }
                )
            else:
                tests.append(
                    {
                        "name": "DCT chi-square pairs (JSteg-style, approximate)",
                        "applicable": True,
                        "indicator": "inconclusive",
                        "note": res.get("reason", "Insufficient data."),
                    }
                )
    elif fmt in LOSSLESS_FORMATS:
        rgb = img.convert("RGB") if img.mode not in ("L", "RGB") else img
        arr = np.asarray(rgb, dtype=np.uint8)
        channels = [("L", arr)] if arr.ndim == 2 else [("R", arr[..., 0]), ("G", arr[..., 1]), ("B", arr[..., 2])]

        color_ratio = noise_like_color_ratio(arr) if arr.ndim == 3 else 0.0
        if color_ratio > NOISE_COLOR_RATIO:
            plausibility_warning = (
                f"Nearly every pixel has a unique colour ({color_ratio:.1%}), which is typical of random-noise or "
                "synthetic test images, not photographs. The LSB tests assume natural image statistics, so their "
                "results were marked inconclusive."
            )

        chi_rows = []
        rs_rows = []
        for name, ch in channels:
            chi = chi_square_pixels(ch)
            chi_rows.append((name, chi["max_p_embedding"]))
            rs = rs_estimate(ch)
            rs_rows.append((name, rs.get("estimated_rate") if rs.get("valid") else None))

        chi_vals = [p for _, p in chi_rows if p is not None]
        max_p = max(chi_vals) if chi_vals else None
        tests.append(
            {
                "name": "Chi-square pairs (pixel domain)",
                "applicable": True,
                "per_channel": {n: (None if p is None else round(p, 6)) for n, p in chi_rows},
                "p_embedding": None if max_p is None else round(max_p, 6),
                "indicator": "inconclusive" if plausibility_warning else _indicator_from_p(max_p),
                "note": "Highest p(embedding) across channels and stream windows (25/50/100%).",
            }
        )
        rs_vals = [r for _, r in rs_rows if r is not None]
        max_rate = max(rs_vals) if rs_vals else None
        tests.append(
            {
                "name": "RS analysis (pixel domain)",
                "applicable": True,
                "per_channel": {n: (None if r is None else round(r, 4)) for n, r in rs_rows},
                "estimated_rate": None if max_rate is None else round(max_rate, 4),
                "indicator": "inconclusive" if plausibility_warning else _indicator_from_rate(max_rate),
                "note": "Estimated fraction of pixels carrying LSB-replacement payload (highest channel).",
            }
        )
    else:
        tests.append(
            {
                "name": "Pixel-domain tests",
                "applicable": False,
                "indicator": "not applicable",
                "note": f"Format '{fmt or 'unknown'}' is not confirmed lossless; tests skipped.",
            }
        )

    flagged = [t["name"] for t in tests if t.get("indicator") == "elevated"]
    ran = [t for t in tests if t.get("applicable")]
    unusable = sum(
        1 for t in tests for v in (t.get("per_channel") or {}).values() if v is None
    )
    if plausibility_warning:
        summary = "Pixel-domain results are inconclusive for this image. " + plausibility_warning
    elif flagged:
        summary = "Elevated indicator(s): " + "; ".join(flagged) + ". Warrants further examination; not proof."
    elif ran:
        summary = "No elevated indicators from the applicable screening tests. This does not exclude hidden content."
    else:
        summary = "No screening test was applicable to this exhibit's format."
    if unusable and not plausibility_warning:
        summary += f" Note: {unusable} channel result(s) were unusable (inconclusive)."

    return {
        "readable": True,
        "file_name": file_name,
        "format": fmt or "unknown",
        "tests": tests,
        "summary": summary,
        "any_elevated": bool(flagged),
        "plausibility_warning": plausibility_warning,
        "unusable_channel_results": unusable,
        "limitations": LIMITATIONS,
    }
