"""Forensic Likelihood Ratio (LR) calibration, Cllr/ECE metrics, Tippett plots, and reliability guardrails."""

import csv
import json
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clipped / (1.0 - p_clipped))


def compute_cllr(log_lr: np.ndarray, labels: np.ndarray) -> float:
    """Compute Brummer & du Preez Log-Likelihood-Ratio Cost (Cllr) in bits."""
    log_lr = np.asarray(log_lr, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    h1_scores = log_lr[labels == 1]  # Stego (H1)
    h0_scores = log_lr[labels == 0]  # Cover (H0)
    if len(h1_scores) == 0 or len(h0_scores) == 0:
        return float("nan")

    # Cllr = 0.5 * mean_H1(log2(1 + 1/LR)) + 0.5 * mean_H0(log2(1 + LR))
    loss_h1 = np.mean(np.logaddexp(0.0, -h1_scores) / np.log(2.0))
    loss_h0 = np.mean(np.logaddexp(0.0, h0_scores) / np.log(2.0))
    return float(0.5 * (loss_h1 + loss_h0))


def compute_cllr_min_pav(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute minimum achievable Cllr via Pool Adjacent Violators (PAV) isotonic calibration."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    n1 = float(np.sum(labels == 1))
    n0 = float(np.sum(labels == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")

    iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
    post_probs = iso.fit_transform(scores, labels)
    prior_log_odds = np.log(n1 / n0)
    opt_log_lr = _safe_logit(post_probs) - prior_log_odds
    return compute_cllr(opt_log_lr, labels)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(probs)
    if n_total == 0:
        return float("nan")

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            bin_conf = float(np.mean(probs[mask]))
            bin_acc = float(np.mean(labels[mask]))
            ece += (np.sum(mask) / n_total) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) from raw or calibrated scores."""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def load_scores_csv(csv_path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Load raw_logit and label arrays from a score CSV file."""
    logits: List[float] = []
    labels: List[int] = []
    with Path(csv_path).open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            logits.append(float(row["raw_logit"]))
            labels.append(int(row["label"]))
    return np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def render_tippett_plot_bytes(
    log10_lr_h1: Sequence[float],
    log10_lr_h0: Sequence[float],
    title: str = "Tippett Plot — Calibrated Likelihood Ratio Distribution",
) -> bytes:
    """Render forensic Tippett exceedance curves for H1 (Stego) and H0 (Cover) as PNG bytes."""
    h1 = np.sort(np.asarray(log10_lr_h1, dtype=np.float64))
    h0 = np.sort(np.asarray(log10_lr_h0, dtype=np.float64))

    all_vals = np.concatenate([h1, h0]) if (len(h1) and len(h0)) else np.array([-2.0, 2.0])
    x_min = float(min(-1.5, np.min(all_vals) - 0.3))
    x_max = float(max(1.5, np.max(all_vals) + 0.3))
    grid = np.linspace(x_min, x_max, 300)

    # Proportion of cases with log10(LR) > threshold
    prop_h1 = np.array([np.mean(h1 > t) for t in grid]) if len(h1) else np.zeros_like(grid)
    prop_h0 = np.array([np.mean(h0 > t) for t in grid]) if len(h0) else np.zeros_like(grid)

    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=160)
    ax.plot(grid, prop_h1 * 100.0, color="#DC2626", linewidth=2.0, label="H1: Stego Present (True Positive Rate)")
    ax.plot(grid, prop_h0 * 100.0, color="#1D4ED8", linewidth=2.0, label="H0: Cover / Clean (False Positive Rate)")
    ax.axvline(0.0, color="#475569", linestyle="--", linewidth=1.1, label="Neutral Evidence: log10(LR) = 0 (LR = 1)")

    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.set_xlabel("Threshold t = log10(LR)", fontsize=9)
    ax.set_ylabel("Cases with log10(LR) > t (%)", fontsize=9)
    ax.set_ylim(-2.0, 103.0)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="best", fontsize=7.8, framealpha=0.92)
    fig.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


class ForensicLRCalibrator:
    """Prior-adjusted Logistic Regression LR calibrator with PAV diagnostics and OOD/reliability guardrails."""

    def __init__(
        self,
        max_cllr: float = 0.85,
        max_cllr_cal: float = 0.25,
        max_ece: float = 0.15,
        ood_z_limit: float = 4.5,
    ) -> None:
        self.max_cllr = float(max_cllr)
        self.max_cllr_cal = float(max_cllr_cal)
        self.max_ece = float(max_ece)
        self.ood_z_limit = float(ood_z_limit)

        self.lr_model = LogisticRegression(solver="lbfgs")
        self.fitted: bool = False
        self.cal_prior_log_odds: float = 0.0
        self.score_mean: float = 0.0
        self.score_std: float = 1.0
        self.validation_metrics: Dict[str, Any] = {}
        self.is_calibrated_reliable: bool = False
        self.unreliable_reasons: List[str] = []

    def fit(
        self,
        cal_logits: np.ndarray,
        cal_labels: np.ndarray,
        val_logits: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Fit prior-adjusted logistic calibration on calibration split and audit on validation split."""
        cal_logits = np.asarray(cal_logits, dtype=np.float64).reshape(-1)
        cal_labels = np.asarray(cal_labels, dtype=np.int64).reshape(-1)

        n1 = float(np.sum(cal_labels == 1))
        n0 = float(np.sum(cal_labels == 0))
        if n1 == 0 or n0 == 0:
            raise ValueError("Calibration split must contain both Cover (0) and Stego (1) samples.")

        self.cal_prior_log_odds = float(np.log(n1 / n0))
        self.score_mean = float(np.mean(cal_logits))
        self.score_std = float(max(np.std(cal_logits), 1e-6))

        self.lr_model.fit(cal_logits.reshape(-1, 1), cal_labels)
        self.fitted = True

        eval_x = np.asarray(val_logits, dtype=np.float64).reshape(-1) if val_logits is not None else cal_logits
        eval_y = np.asarray(val_labels, dtype=np.int64).reshape(-1) if val_labels is not None else cal_labels

        log_lr = self.transform_log_lr(eval_x)
        # Equal-prior posterior P(H1 | x, prior=0.5) for ECE evaluation
        equal_prior_probs = 1.0 / (1.0 + np.exp(-log_lr))

        cllr = compute_cllr(log_lr, eval_y)
        cllr_min = compute_cllr_min_pav(eval_x, eval_y)
        cllr_cal = max(0.0, cllr - cllr_min)
        ece = compute_ece(equal_prior_probs, eval_y, n_bins=10)
        eer = compute_eer(log_lr, eval_y)

        reasons: List[str] = []
        if np.isnan(cllr) or cllr >= self.max_cllr:
            reasons.append(f"Cllr={cllr:.4f} exceeds threshold {self.max_cllr:.2f}")
        if np.isnan(cllr_cal) or cllr_cal >= self.max_cllr_cal:
            reasons.append(f"Cllr_cal={cllr_cal:.4f} exceeds threshold {self.max_cllr_cal:.2f}")
        if np.isnan(ece) or ece >= self.max_ece:
            reasons.append(f"ECE={ece:.4f} exceeds threshold {self.max_ece:.2f}")

        self.unreliable_reasons = reasons
        self.is_calibrated_reliable = len(reasons) == 0
        self.validation_metrics = {
            "cllr": round(cllr, 6),
            "cllr_min": round(cllr_min, 6),
            "cllr_cal": round(cllr_cal, 6),
            "ece": round(ece, 6),
            "eer": round(eer, 6),
            "reliable": self.is_calibrated_reliable,
            "unreliable_reasons": reasons,
        }
        return self.validation_metrics

    def transform_log_lr(self, logits: Union[float, np.ndarray]) -> np.ndarray:
        """Convert raw detector logit(s) into natural-log Likelihood Ratio ln(LR)."""
        if not self.fitted:
            raise RuntimeError("ForensicLRCalibrator must be fitted before calling transform_log_lr.")
        arr = np.asarray(logits, dtype=np.float64).reshape(-1, 1)
        # Decision function gives log(P(H1|x)/P(H0|x)) under calibration prior; subtract prior log-odds
        posterior_log_odds = self.lr_model.decision_function(arr)
        return posterior_log_odds - self.cal_prior_log_odds

    def predict_lr(self, raw_logit: float, force_unreliable_reason: Optional[str] = None) -> Dict[str, Any]:
        """Return calibrated LR, log10(LR), verbal support scale, or explicit 'LR not reliable' status."""
        if not self.fitted:
            return {
                "status": "LR not reliable",
                "reliable": False,
                "lr_value": None,
                "log10_lr": None,
                "reliability_note": "LR calibrator not fitted yet.",
            }

        reasons = list(self.unreliable_reasons)
        if force_unreliable_reason:
            reasons.append(force_unreliable_reason)

        z_dist = abs(float(raw_logit) - self.score_mean) / self.score_std
        if z_dist > self.ood_z_limit:
            reasons.append(f"Sample score z-deviation ({z_dist:.2f}) exceeds OOD limit ({self.ood_z_limit:.1f})")

        if reasons:
            return {
                "status": "LR not reliable",
                "reliable": False,
                "lr_value": "Suppressed (LR not reliable)",
                "log10_lr": "Suppressed",
                "reliability_note": "LR not reliable: " + "; ".join(reasons),
                "validation_metrics": self.validation_metrics,
            }

        ln_lr = float(self.transform_log_lr(raw_logit)[0])
        # Clip extreme display exponents to prevent overflow while preserving scale
        ln_lr_clipped = float(np.clip(ln_lr, -23.0, 23.0))
        log10_lr = ln_lr_clipped / np.log(10.0)
        lr_val = float(np.exp(ln_lr_clipped))

        if log10_lr >= 2.0:
            verbal = "Strong statistical support for H1 (steganographic embedding)"
        elif log10_lr >= 0.5:
            verbal = "Moderate statistical support for H1 (steganographic embedding)"
        elif log10_lr > -0.5:
            verbal = "Inconclusive / near-neutral evidential weight (LR near 1)"
        elif log10_lr > -2.0:
            verbal = "Moderate statistical support for H0 (unmodified cover)"
        else:
            verbal = "Strong statistical support for H0 (unmodified cover)"

        return {
            "status": "Calibrated LR Valid",
            "reliable": True,
            "lr_value": round(lr_val, 4),
            "log10_lr": round(log10_lr, 4),
            "verbal_scale": verbal,
            "reliability_note": (
                f"Calibrated within valid bounds (Val Cllr={self.validation_metrics.get('cllr')}, "
                f"Cllr_cal={self.validation_metrics.get('cllr_cal')}, ECE={self.validation_metrics.get('ece')})."
            ),
            "validation_metrics": self.validation_metrics,
        }

    def save(self, path: Union[str, Path]) -> Path:
        """Persist fitted calibrator parameters and validation metrics as JSON."""
        if not self.fitted:
            raise RuntimeError("Cannot save an unfitted calibrator.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "coef": float(self.lr_model.coef_[0][0]),
            "intercept": float(self.lr_model.intercept_[0]),
            "cal_prior_log_odds": self.cal_prior_log_odds,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "max_cllr": self.max_cllr,
            "max_cllr_cal": self.max_cllr_cal,
            "max_ece": self.max_ece,
            "ood_z_limit": self.ood_z_limit,
            "is_calibrated_reliable": self.is_calibrated_reliable,
            "unreliable_reasons": self.unreliable_reasons,
            "validation_metrics": self.validation_metrics,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ForensicLRCalibrator":
        """Load a persisted calibrator JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(
            max_cllr=data["max_cllr"],
            max_cllr_cal=data["max_cllr_cal"],
            max_ece=data["max_ece"],
            ood_z_limit=data["ood_z_limit"],
        )
        obj.lr_model.classes_ = np.array([0, 1], dtype=np.int64)
        obj.lr_model.coef_ = np.array([[float(data["coef"])]], dtype=np.float64)
        obj.lr_model.intercept_ = np.array([float(data["intercept"])], dtype=np.float64)
        obj.cal_prior_log_odds = float(data["cal_prior_log_odds"])
        obj.score_mean = float(data["score_mean"])
        obj.score_std = float(data["score_std"])
        obj.is_calibrated_reliable = bool(data["is_calibrated_reliable"])
        obj.unreliable_reasons = list(data["unreliable_reasons"])
        obj.validation_metrics = dict(data["validation_metrics"])
        obj.fitted = True
        return obj
