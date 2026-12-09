"""Unit tests for stegoproof.statistical_tests (run with pytest or `python tests/test_statistical_tests.py`)."""

import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stegoproof.statistical_tests import (  # noqa: E402
    analyze_statistical_tests_from_bytes,
    approx_luma_coefficients,
    pairs_chi_square,
    rs_estimate,
)


def _smooth_cover(size: int = 256, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    base = 110 + 40 * np.sin(x / 31.0) + 35 * np.cos(y / 23.0) + 15 * np.sin((x + y) / 47.0)
    return np.clip(np.rint(base + rng.normal(0, 2.0, base.shape)), 0, 255).astype(np.uint8)


def _lsb_replace(arr: np.ndarray, rate: float, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = arr.copy()
    mask = rng.random(arr.shape) < rate
    bits = rng.integers(0, 2, arr.shape, dtype=np.uint8)
    out[mask] = (out[mask] & 0xFE) | bits[mask]
    return out


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_pairs_chi_square_flags_equalized_pairs():
    even = np.array([300, 120, 400, 80, 260, 150] * 5, dtype=float)
    odd = np.array([100, 380, 90, 420, 110, 330] * 5, dtype=float)
    cover = pairs_chi_square(even, odd)
    total = even + odd
    equalized = pairs_chi_square(total / 2, total / 2)
    assert cover["valid"] and equalized["valid"]
    assert cover["p_embedding"] < 0.001
    assert equalized["p_embedding"] > 0.99


def test_pairs_chi_square_rejects_tiny_input():
    res = pairs_chi_square(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert res["valid"] is False


def test_rs_estimate_separates_cover_from_full_lsb_stego():
    cover = _smooth_cover()
    cover_res = rs_estimate(cover)
    assert cover_res["valid"] and cover_res["estimated_rate"] < 0.10
    # RS can legitimately return "no usable estimate" on some fully embedded images, so check
    # across several payload seeds: every usable estimate must be high, and most must be usable.
    usable = []
    for seed in range(5, 13):
        res = rs_estimate(_lsb_replace(cover, rate=1.0, seed=seed))
        if res["valid"]:
            usable.append(res["estimated_rate"])
    assert len(usable) >= 4
    assert all(rate > 0.60 for rate in usable)


def test_rs_estimate_rejects_out_of_range_values():
    # Synthetic checkerboard-like content violates RS assumptions; any returned estimate
    # must be inside [0, 1] or be marked invalid, never an impossible rate such as 1.45.
    rng = np.random.default_rng(4)
    for _ in range(20):
        img = rng.integers(0, 256, (128, 128), dtype=np.uint8)
        img[::2] = img[1::2]  # duplicated rows: unnatural structure
        res = rs_estimate(img)
        assert (not res["valid"]) or 0.0 <= res["estimated_rate"] <= 1.0


def test_rs_estimate_small_image_is_invalid():
    assert rs_estimate(np.zeros((10, 10), dtype=np.uint8))["valid"] is False


def test_png_pipeline_rs_flags_stego_but_not_cover():
    cover = _smooth_cover()
    rgb_cover = np.stack([cover] * 3, axis=-1)
    rgb_stego = np.stack([_lsb_replace(cover, 1.0, seed=s) for s in (11, 12, 13)], axis=-1)

    res_cover = analyze_statistical_tests_from_bytes(_png_bytes(rgb_cover), "cover.png")
    res_stego = analyze_statistical_tests_from_bytes(_png_bytes(rgb_stego), "stego.png")
    assert res_cover["readable"] and res_stego["readable"]
    rs_cover = {t["name"]: t for t in res_cover["tests"]}["RS analysis (pixel domain)"]
    rs_stego = {t["name"]: t for t in res_stego["tests"]}["RS analysis (pixel domain)"]
    assert rs_cover["indicator"] == "no indication"
    assert rs_stego["indicator"] == "elevated"
    assert res_stego["any_elevated"] is True


def test_png_chi_square_flags_equalized_parity():
    # Cover whose even pixel values are much more frequent than odd ones; full LSB embedding
    # equalizes each (2k, 2k+1) pair, which the chi-square test must flag.
    rng = np.random.default_rng(21)
    base = np.clip(np.rint(rng.normal(128, 30, (256, 256))), 2, 250).astype(np.uint8)
    base = (base & 0xFE) | (rng.random(base.shape) < 0.15).astype(np.uint8)
    stego = _lsb_replace(base, 1.0, seed=22)
    by_cover = {t["name"]: t for t in analyze_statistical_tests_from_bytes(_png_bytes(base), "c.png")["tests"]}
    by_stego = {t["name"]: t for t in analyze_statistical_tests_from_bytes(_png_bytes(stego), "s.png")["tests"]}
    assert by_cover["Chi-square pairs (pixel domain)"]["indicator"] == "no indication"
    assert by_stego["Chi-square pairs (pixel domain)"]["indicator"] == "elevated"


def test_random_noise_png_is_marked_inconclusive_not_elevated():
    noise = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    res = analyze_statistical_tests_from_bytes(_png_bytes(noise), "noise.png")
    assert res["readable"]
    assert res["plausibility_warning"]
    assert res["any_elevated"] is False
    pixel_tests = [t for t in res["tests"] if t.get("applicable")]
    assert pixel_tests and all(t["indicator"] == "inconclusive" for t in pixel_tests)


def test_natural_like_png_has_no_plausibility_warning():
    cover = _smooth_cover()
    res = analyze_statistical_tests_from_bytes(_png_bytes(np.stack([cover] * 3, axis=-1)), "c.png")
    assert res["plausibility_warning"] is None


def test_jpeg_skips_pixel_tests_and_runs_dct_test():
    rng = np.random.default_rng(1)
    arr = np.clip(_smooth_cover(128)[..., None].repeat(3, axis=-1).astype(int) + rng.integers(-6, 7, (128, 128, 3)), 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    res = analyze_statistical_tests_from_bytes(buf.getvalue(), "x.jpg")
    assert res["readable"] and res["format"] == "JPEG"
    by_name = {t["name"]: t for t in res["tests"]}
    assert by_name["Chi-square pairs (pixel domain)"]["indicator"] == "not applicable"
    assert by_name["RS analysis (pixel domain)"]["indicator"] == "not applicable"
    dct = by_name["DCT chi-square pairs (JSteg-style, approximate)"]
    assert dct["indicator"] in {"no indication", "elevated", "inconclusive"}


def test_approx_coefficients_shape_and_dc_block_mean():
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(flat).save(buf, format="JPEG", quality=95)
    img = Image.open(BytesIO(buf.getvalue()))
    coeffs = approx_luma_coefficients(img)
    assert coeffs.shape == (64, 8, 8)
    assert np.all(np.abs(coeffs[:, 1:, :]) <= 1) and np.all(np.abs(coeffs[:, 0, 0]) <= 1)


def test_unreadable_bytes_reported_not_raised():
    res = analyze_statistical_tests_from_bytes(b"not an image", "bad.bin")
    assert res["readable"] is False and "error" in res


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print("FAIL", name, "->", repr(exc))
    sys.exit(1 if failed else 0)
