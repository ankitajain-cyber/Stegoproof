"""Block-wise statistical noise residual and LSB anomaly heatmap for StegoProof."""

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
from PIL import Image


def _compute_highpass_residual(gray: np.ndarray) -> np.ndarray:
    """Compute a 3x3 Laplacian high-pass noise residual without external SciPy deps."""
    padded = np.pad(gray.astype(np.float64), pad_width=1, mode="reflect")
    center = padded[1:-1, 1:-1]
    neighbors = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
    )
    return 4.0 * center - neighbors


def _robust_z_positive(matrix: np.ndarray) -> np.ndarray:
    """Compute positive robust z-scores using median and MAD (safe on flat images)."""
    med = float(np.median(matrix))
    mad = float(np.median(np.abs(matrix - med)))
    if mad > 1e-9:
        scale = 1.4826 * mad
    else:
        std = float(np.std(matrix))
        scale = std if std > 1e-9 else 1.0
    z = (matrix - med) / scale
    return np.clip(z, 0.0, None)


def _score_to_heatmap_rgb(norm_grid: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Map [0, 1] block anomaly scores to an RGB thermal colormap resized to image dims."""
    # Thermal gradient: 0.0 -> dark blue (15, 25, 90), 0.5 -> amber (245, 165, 20), 1.0 -> crimson (225, 25, 25)
    t = np.clip(norm_grid, 0.0, 1.0)
    r = np.where(t < 0.5, 15.0 + (245.0 - 15.0) * (t * 2.0), 245.0 + (225.0 - 245.0) * ((t - 0.5) * 2.0))
    g = np.where(t < 0.5, 25.0 + (165.0 - 25.0) * (t * 2.0), 165.0 + (25.0 - 165.0) * ((t - 0.5) * 2.0))
    b = np.where(t < 0.5, 90.0 + (20.0 - 90.0) * (t * 2.0), 20.0 + (25.0 - 20.0) * ((t - 0.5) * 2.0))

    grid_rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    heat_img = Image.fromarray(grid_rgb, mode="RGB").resize(
        (target_w, target_h), resample=Image.Resampling.NEAREST
    )
    return np.asarray(heat_img, dtype=np.uint8)


def generate_block_heatmap_from_bytes(
    data: bytes,
    file_name: str = "memory_buffer",
    block_size: int = 16,
    alpha: float = 0.48,
) -> Dict[str, Any]:
    """Analyze spatial blocks for high-pass residual & LSB transition anomalies."""
    try:
        with Image.open(BytesIO(data)) as img:
            rgb_img = img.convert("RGB")
            rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    except Exception as exc:
        return {
            "readable": False,
            "file_name": file_name,
            "error": f"Unable to decode image for heatmap: {exc}",
            "heatmap_png_bytes": None,
        }

    height, width, _ = rgb_arr.shape
    effective_block = block_size if min(height, width) >= block_size * 2 else max(4, min(height, width) // 4)
    rows = max(1, height // effective_block)
    cols = max(1, width // effective_block)

    crop_h = rows * effective_block
    crop_w = cols * effective_block
    cropped_rgb = rgb_arr[:crop_h, :crop_w, :]

    # Luminance approximation for residual extraction
    gray = (
        0.299 * cropped_rgb[:, :, 0]
        + 0.587 * cropped_rgb[:, :, 1]
        + 0.114 * cropped_rgb[:, :, 2]
    )
    residual = _compute_highpass_residual(gray)

    # LSB plane across R, G, B channels
    lsb = (cropped_rgb & 1).astype(np.float64)

    residual_var_grid = np.zeros((rows, cols), dtype=np.float64)
    lsb_randomness_grid = np.zeros((rows, cols), dtype=np.float64)

    for r_idx in range(rows):
        y0 = r_idx * effective_block
        y1 = y0 + effective_block
        for c_idx in range(cols):
            x0 = c_idx * effective_block
            x1 = x0 + effective_block

            patch_res = residual[y0:y1, x0:x1]
            residual_var_grid[r_idx, c_idx] = float(np.var(patch_res))

            patch_lsb = lsb[y0:y1, x0:x1, :]
            if effective_block > 1:
                h_diff = np.mean(np.abs(patch_lsb[:, 1:, :] - patch_lsb[:, :-1, :]))
                v_diff = np.mean(np.abs(patch_lsb[1:, :, :] - patch_lsb[:-1, :, :]))
                trans_rate = 0.5 * (float(h_diff) + float(v_diff))
            else:
                trans_rate = 0.0
            # Proximity to 0.50 (maximum entropy random bit transitions)
            lsb_randomness_grid[r_idx, c_idx] = max(0.0, 1.0 - 2.0 * abs(trans_rate - 0.5))

    z_res = _robust_z_positive(residual_var_grid)
    z_lsb = _robust_z_positive(lsb_randomness_grid)

    # Combine normalized z-scores (60% high-pass residual outlier, 40% LSB randomness outlier)
    combined_z = 0.6 * z_res + 0.4 * z_lsb
    max_z = float(np.max(combined_z))
    norm_grid = combined_z / max_z if max_z > 1e-9 else np.zeros_like(combined_z)

    # Flag blocks exceeding 2.5 robust z-score units
    suspicious_mask = combined_z >= 2.5
    suspicious_count = int(np.sum(suspicious_mask))

    flat_indices = np.argsort(combined_z.ravel())[::-1]
    top_blocks: List[Dict[str, Any]] = []
    for flat_idx in flat_indices[:5]:
        r_i, c_i = divmod(int(flat_idx), cols)
        score_val = float(combined_z[r_i, c_i])
        if score_val <= 0.0:
            continue
        top_blocks.append(
            {
                "block_row": r_i,
                "block_col": c_i,
                "pixel_box": [
                    c_i * effective_block,
                    r_i * effective_block,
                    (c_i + 1) * effective_block,
                    (r_i + 1) * effective_block,
                ],
                "anomaly_z_score": round(score_val, 3),
                "residual_variance": round(float(residual_var_grid[r_i, c_i]), 2),
                "lsb_randomness": round(float(lsb_randomness_grid[r_i, c_i]), 3),
            }
        )

    # Blend original image with thermal heatmap overlay
    heat_rgb = _score_to_heatmap_rgb(norm_grid, height, width)
    blended = (
        (1.0 - alpha) * rgb_arr.astype(np.float64) + alpha * heat_rgb.astype(np.float64)
    ).clip(0, 255).astype(np.uint8)

    out_buf = BytesIO()
    Image.fromarray(blended, mode="RGB").save(out_buf, format="PNG")

    return {
        "readable": True,
        "file_name": file_name,
        "error": None,
        "image_width": width,
        "image_height": height,
        "block_size": effective_block,
        "grid_rows": rows,
        "grid_cols": cols,
        "total_blocks": rows * cols,
        "suspicious_block_count": suspicious_count,
        "max_anomaly_z_score": round(max_z, 3),
        "mean_anomaly_z_score": round(float(np.mean(combined_z)), 3),
        "top_suspicious_blocks": top_blocks,
        "heatmap_png_bytes": out_buf.getvalue(),
    }


def generate_block_heatmap_from_file(
    path: Union[str, Path],
    block_size: int = 16,
    alpha: float = 0.48,
) -> Dict[str, Any]:
    """Read an image file from disk and generate its block-wise statistical heatmap."""
    file_path = Path(path)
    if not file_path.is_file():
        return {
            "readable": False,
            "file_name": file_path.name,
            "error": f"File not found: {file_path}",
            "heatmap_png_bytes": None,
        }
    return generate_block_heatmap_from_bytes(
        file_path.read_bytes(),
        file_name=file_path.name,
        block_size=block_size,
        alpha=alpha,
    )
