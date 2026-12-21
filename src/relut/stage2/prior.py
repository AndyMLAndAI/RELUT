"""Global parametric forward prior in canonical Rec.709 + Log space."""

from __future__ import annotations

import numpy as np
from relut.color.profiles import AppleLog2Profile, LogProfile


def _build_prior_features(x_log: np.ndarray, profile: LogProfile) -> np.ndarray:
    """Construct smooth 16-term hybrid canonical-Rec.709 + Log basis for global LUT extrapolation."""
    z = profile.to_canonical_rec709(x_log)
    r, g, b = z[:, 0], z[:, 1], z[:, 2]
    xr, xg, xb = x_log[:, 0], x_log[:, 1], x_log[:, 2]
    return np.column_stack(
        [
            np.ones(len(z), dtype=np.float64),
            r,
            g,
            b,
            r * r,
            g * g,
            b * b,
            r * g,
            r * b,
            g * b,
            r * r * r,
            g * g * g,
            b * b * b,
            xr,
            xg,
            xb,
        ]
    )


def fit_canonical_forward_prior(
    x_log_pts: np.ndarray,
    y_graded_pts: np.ndarray,
    weights: np.ndarray,
    profile: LogProfile | None = None,
    lut_size: int = 33,
    ridge_alpha: float = 1e-3,
) -> np.ndarray:
    """Fit a weighted ridge-regularized parametric forward LUT over all N^3 lattice vertices.

    Extrapolates cleanly to unobserved corners of the 33^3 cube while anchoring observed colors.
    """
    if lut_size < 2:
        raise ValueError(f"lut_size must be >= 2, got {lut_size}")
    prof = profile or AppleLog2Profile()
    pts_x = np.asarray(x_log_pts, dtype=np.float64).reshape(-1, 3)
    pts_y = np.asarray(y_graded_pts, dtype=np.float64).reshape(-1, 3)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if pts_x.shape[0] == 0:
        raise ValueError("Cannot fit canonical forward prior with 0 points")
    if pts_x.shape != pts_y.shape:
        raise ValueError(f"Shape mismatch in fit_canonical_forward_prior: {pts_x.shape} vs {pts_y.shape}")
    if w.shape[0] != pts_x.shape[0]:
        raise ValueError(f"Weight length {w.shape[0]} does not match points {pts_x.shape[0]}")
    w = np.maximum(np.nan_to_num(w, nan=0.0, posinf=1.0, neginf=0.0), 1e-6)
    w = w / np.mean(w)

    # Subsample deterministically if extremely large for fast ridge fit
    if pts_x.shape[0] > 100_000:
        step = pts_x.shape[0] // 100_000
        pts_x = pts_x[::step]
        pts_y = pts_y[::step]
        w = w[::step]

    feat = _build_prior_features(pts_x, prof)  # (M, 16)
    sqrt_w = np.sqrt(w)[:, None]
    fw = feat * sqrt_w
    yw = pts_y * sqrt_w

    gram = fw.T @ fw
    rhs = fw.T @ yw
    reg_scale = max(ridge_alpha * len(pts_x), 1e-6)
    reg = reg_scale * np.eye(feat.shape[1], dtype=np.float64)
    reg[0, 0] *= 0.01  # Minimal penalty on bias intercept
    theta = np.linalg.solve(gram + reg, rhs)  # (16, 3)

    # Evaluate over full N^3 [B, G, R] lattice
    g = np.linspace(0.0, 1.0, lut_size, dtype=np.float64)
    bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")
    grid_log = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    grid_feat = _build_prior_features(grid_log, prof)
    prior_flat = np.clip(grid_feat @ theta, 0.0, 1.0)
    return prior_flat.reshape(lut_size, lut_size, lut_size, 3).astype(np.float32)
