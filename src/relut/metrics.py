"""Evaluation metrics for Stage 1 Log reconstruction and Stage 2 LUT retracing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import cv2
import numpy as np
from relut.color.profiles import delta_e_2000


@dataclass
class AccuracyReport:
    mae: float
    rmse: float
    accuracy_pct: float
    psnr_db: float
    ssim: float
    code_10bit_mae: float
    delta_e_2000_mean: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch in compute_psnr: {p.shape} vs {g.shape}")
    mse = float(np.mean(np.square(p - g)))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean windowed SSIM across image(s) (H, W, 3) or (N, H, W, 3) in [0, 1]."""
    p = np.asarray(pred, dtype=np.float32)
    g = np.asarray(gt, dtype=np.float32)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch in compute_ssim: {p.shape} vs {g.shape}")
    if p.size == 0:
        raise ValueError("Cannot compute SSIM on empty arrays")
    if p.ndim == 3:
        p = p[None, ...]
        g = g[None, ...]
    elif p.ndim != 4:
        raise ValueError(f"Expected 3D or 4D array for compute_ssim, got shape {p.shape}")
    c1 = 0.01**2
    c2 = 0.03**2
    scores = []
    for i in range(p.shape[0]):
        img1 = p[i]
        img2 = g[i]
        mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = np.maximum(cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq, 0.0)
        sigma2_sq = np.maximum(cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq, 0.0)
        sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2
        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_map = num / np.maximum(den, 1e-12)
        scores.append(float(np.mean(ssim_map)))
    return float(np.mean(scores))


def evaluate_frames(
    pred: np.ndarray,
    gt: np.ndarray,
    compute_de2000: bool = False,
) -> AccuracyReport:
    """Compute standardized accuracy metrics between predicted and ground-truth frames in [0, 1]."""
    p_raw = np.asarray(pred, dtype=np.float64)
    g_raw = np.asarray(gt, dtype=np.float64)
    if p_raw.shape != g_raw.shape:
        raise ValueError(f"Shape mismatch in evaluate_frames: {p_raw.shape} vs {g_raw.shape}")
    if p_raw.size == 0:
        raise ValueError("Cannot evaluate empty frame arrays")
    p = np.clip(p_raw, 0.0, 1.0)
    g = np.clip(g_raw, 0.0, 1.0)
    diff = np.abs(p - g)
    mae = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(np.square(diff))))
    acc = (1.0 - mae) * 100.0
    psnr_db = compute_psnr(p, g)
    ssim = compute_ssim(p, g)
    code_10bit = mae * 1023.0
    de_mean: float | None = None
    if compute_de2000:
        flat_p = p.reshape(-1, 3)
        flat_g = g.reshape(-1, 3)
        if flat_p.shape[0] > 40_000:
            step = flat_p.shape[0] // 40_000
            flat_p = flat_p[::step]
            flat_g = flat_g[::step]
        de_mean = float(np.mean(delta_e_2000(flat_p, flat_g)))
    return AccuracyReport(
        mae=mae,
        rmse=rmse,
        accuracy_pct=acc,
        psnr_db=psnr_db,
        ssim=ssim,
        code_10bit_mae=code_10bit,
        delta_e_2000_mean=de_mean,
    )
