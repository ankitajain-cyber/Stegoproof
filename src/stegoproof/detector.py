"""SRM high-pass residual filter bank and lightweight CNN steganalysis detector."""

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _build_srm_kernels() -> torch.Tensor:
    """Construct 6 canonical Spatial Rich Model (SRM) 5x5 high-pass residual kernels."""
    # 1. KV kernel (5x5 high-order residual filter widely used in steganalysis)
    kv = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    ) / 12.0

    # 2. 3x3 SQUARE / Laplacian residual padded to 5x5
    sq3 = np.zeros((5, 5), dtype=np.float32)
    sq3[1:4, 1:4] = np.array(
        [
            [-1, 2, -1],
            [2, -4, 2],
            [-1, 2, -1],
        ],
        dtype=np.float32,
    ) / 4.0

    # 3. Horizontal 2nd-order difference [-1, 2, -1]
    h2 = np.zeros((5, 5), dtype=np.float32)
    h2[2, 1:4] = np.array([-1.0, 2.0, -1.0], dtype=np.float32) / 2.0

    # 4. Vertical 2nd-order difference [-1, 2, -1]^T
    v2 = np.zeros((5, 5), dtype=np.float32)
    v2[1:4, 2] = np.array([-1.0, 2.0, -1.0], dtype=np.float32) / 2.0

    # 5. Diagonal 2nd-order difference
    d1 = np.zeros((5, 5), dtype=np.float32)
    d1[1, 1] = -1.0 / 2.0
    d1[2, 2] = 2.0 / 2.0
    d1[3, 3] = -1.0 / 2.0

    # 6. Anti-diagonal 2nd-order difference
    d2 = np.zeros((5, 5), dtype=np.float32)
    d2[1, 3] = -1.0 / 2.0
    d2[2, 2] = 2.0 / 2.0
    d2[3, 1] = -1.0 / 2.0

    base_kernels = [kv, sq3, h2, v2, d1, d2]  # 6 filters
    # Apply each filter independently to R, G, B channels -> 18 output channels
    weight = np.zeros((18, 3, 5, 5), dtype=np.float32)
    for k_idx, kernel in enumerate(base_kernels):
        for ch in range(3):
            weight[k_idx * 3 + ch, ch, :, :] = kernel

    return torch.from_numpy(weight)


class SRMFilterBank(nn.Module):
    """Fixed high-pass residual preprocessing layer with truncated activation."""

    def __init__(self, truncate_threshold: float = 3.0) -> None:
        super().__init__()
        self.register_buffer("weight", _build_srm_kernels())
        self.truncate_threshold = float(truncate_threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x expected in [0, 255] float range so kernel residuals match standard SRM scale
        residuals = F.conv2d(x, self.weight, bias=None, stride=1, padding=2)
        return torch.clamp(residuals, -self.truncate_threshold, self.truncate_threshold)


class ConvBlock(nn.Module):
    """Steganalysis convolutional block preserving subtle high-frequency statistics."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StegoNet(nn.Module):
    """Lightweight SRM-fronted CNN outputting raw uncalibrated detection logits."""

    def __init__(self, dropout: float = 0.25) -> None:
        super().__init__()
        self.srm = SRMFilterBank(truncate_threshold=3.0)
        self.features = nn.Sequential(
            ConvBlock(18, 32, pool=False),
            ConvBlock(32, 32, pool=True),
            ConvBlock(32, 64, pool=True),
            ConvBlock(64, 128, pool=True),
            ConvBlock(128, 256, pool=True),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accepts [B, 3, H, W] in [0, 1] or [0, 255]; normalize to [0, 255] for SRM
        if x.max() <= 1.0:
            x = x * 255.0
        h = self.srm(x)
        h = self.features(h)
        h = self.gap(h)
        logit = self.classifier(h)
        return logit.squeeze(-1)


def preprocess_image_bytes(
    image_bytes: bytes,
    image_size: int = 256,
) -> torch.Tensor:
    """Decode raw image bytes into a [1, 3, H, W] float32 tensor in [0, 1] without destructive resampling when possible."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        # Center-crop if larger than image_size to preserve native pixel/DCT residual statistics
        if w >= image_size and h >= image_size:
            left = (w - image_size) // 2
            top = (h - image_size) // 2
            rgb = rgb.crop((left, top, left + image_size, top + image_size))
        else:
            rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)

        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor


class StegoDetector:
    """Inference wrapper for StegoNet checkpoints returning raw logits for LR calibration."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        image_size: int = 256,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size
        self.model = StegoNet().to(self.device)
        self.model.eval()
        self.checkpoint_loaded = False
        self.checkpoint_meta: Dict[str, Any] = {}

        if checkpoint_path is not None:
            ckpt_file = Path(checkpoint_path)
            if ckpt_file.is_file():
                payload = torch.load(ckpt_file, map_location=self.device, weights_only=True)
                state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
                self.model.load_state_dict(state_dict)
                self.model.eval()
                self.checkpoint_loaded = True
                if isinstance(payload, dict):
                    self.checkpoint_meta = {k: v for k, v in payload.items() if k != "model_state_dict"}

    @torch.inference_mode()
    def predict_logit_from_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        """Compute raw detector logit s(x) from image bytes."""
        if not self.checkpoint_loaded:
            return {
                "available": False,
                "status": "checkpoint_missing",
                "raw_logit": None,
                "reason": "Trained StegoNet checkpoint (.pt) not loaded yet.",
            }

        x = preprocess_image_bytes(image_bytes, image_size=self.image_size).to(self.device)
        logit = float(self.model(x).item())
        return {
            "available": True,
            "status": "ok",
            "raw_logit": round(logit, 6),
            "model_arch": "StegoNet-SRM",
            "checkpoint_meta": self.checkpoint_meta,
        }

    @torch.inference_mode()
    def predict_logit_from_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Compute raw detector logit s(x) from an image file path."""
        data = Path(file_path).read_bytes()
        return self.predict_logit_from_bytes(data)
