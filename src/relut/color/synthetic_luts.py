"""Procedural realistic 3D LUT generator for training AI residual sprinkles."""

from __future__ import annotations

import numpy as np
from relut.color.profiles import (
    AppleLog2Profile,
    LogProfile,
    compress_highlight_shoulder,
    linear_to_rec709_oetf,
)


def _identity_lattice(size: int = 33) -> np.ndarray:
    g = np.linspace(0.0, 1.0, size, dtype=np.float64)
    bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([rr, gg, bb], axis=-1)


def _smooth_scurve(x: np.ndarray, strength: float, pivot: float = 0.45) -> np.ndarray:
    """Smooth parametric S-curve preserving [0, 1] endpoints."""
    if abs(strength) < 1e-4:
        return x
    # Logit-like smooth contrast curve around pivot
    k = float(np.clip(strength, -0.8, 1.6))
    x_c = np.clip(x, 0.0, 1.0)
    if k >= 0.0:
        p = 1.0 + 1.8 * k
        lo = np.power(np.clip(x_c / max(pivot, 1e-4), 0.0, 1.0), p) * pivot
        hi = 1.0 - np.power(np.clip((1.0 - x_c) / max(1.0 - pivot, 1e-4), 0.0, 1.0), p) * (1.0 - pivot)
        return np.where(x_c <= pivot, lo, hi)
    # Soft fade / reduced contrast
    alpha = -k * 0.55
    return (1.0 - alpha) * x_c + alpha * (0.15 + 0.70 * x_c)


def _rgb_to_hue_sat_luma(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mx = np.max(rgb, axis=-1)
    mn = np.min(rgb, axis=-1)
    diff = mx - mn
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    sat = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = np.zeros_like(mx)
    m_r = (diff > 1e-6) & (mx == r)
    m_g = (diff > 1e-6) & (mx == g)
    m_b = (diff > 1e-6) & (mx == b)
    hue[m_r] = ((g[m_r] - b[m_r]) / diff[m_r]) % 6.0
    hue[m_g] = ((b[m_g] - r[m_g]) / diff[m_g]) + 2.0
    hue[m_b] = ((r[m_b] - g[m_b]) / diff[m_b]) + 4.0
    hue = (hue / 6.0) % 1.0
    return hue, sat, luma


def generate_synthetic_lut(
    rng: np.random.Generator,
    profile: LogProfile | None = None,
    size: int = 33,
    force_monochrome: bool | None = None,
) -> np.ndarray:
    """Generate a physically plausible creative Log -> Rec.709 3D LUT of shape (N, N, N, 3)."""
    if size < 2:
        raise ValueError(f"LUT size must be >= 2, got {size}")
    prof = profile or AppleLog2Profile()
    grid_log = _identity_lattice(size)

    # 1. Centered around standard Apple Log 2 -> Rec.709 display gain (~1.24x)
    exposure_stops = float(np.clip(rng.normal(0.0, 0.04), -0.10, 0.10))
    lin_native = prof.log_to_linear(grid_log) * prof.default_display_gain * (2.0 ** exposure_stops)

    # Subtle creative white balance / color crosstalk
    wb_gains = np.exp(rng.normal(0.0, 0.035, size=3))
    wb_gains = wb_gains / np.mean(wb_gains)
    lin_native = lin_native * wb_gains

    lin_709 = lin_native @ prof.linear_to_rec709_matrix().T

    # 2. Realistic filmic highlight rolloff matching Rec.709 / Resolve CST LUTs
    knee = float(rng.uniform(0.80, 0.94))
    max_lin = float(rng.uniform(1.8, 3.6))
    lin_comp = compress_highlight_shoulder(lin_709, knee=knee, max_in=max_lin)

    # Optional subtle gamut crosstalk / film print matrix in linear Rec.709
    mix_strength = float(rng.uniform(0.0, 0.08))
    rand_mat = np.eye(3) + rng.normal(0.0, mix_strength, size=(3, 3))
    rand_mat = rand_mat / np.maximum(rand_mat.sum(axis=1, keepdims=True), 0.5)
    lin_comp = np.clip(lin_comp @ rand_mat.T, 0.0, 1.0)

    # 3. Display OETF (blend between Rec.709 and gamma 2.2/2.4)
    gamma_out = float(rng.uniform(0.43, 0.47))
    base_709 = linear_to_rec709_oetf(lin_comp)
    gamma_curve = np.power(np.clip(lin_comp, 0.0, 1.0), gamma_out)
    blend_g = float(rng.uniform(0.0, 0.4))
    graded = (1.0 - blend_g) * base_709 + blend_g * gamma_curve

    # 4. Archetype-consistent creative tone curve (Airy/Faded lift vs Moody/Contrast)
    style_roll = rng.random()
    if style_roll < 0.35:
        # Bright & Airy / Soft Portrait / Faded Kodak family: lifted shadows + soft ceiling
        contrast = float(rng.uniform(-0.22, 0.02))
        gamma_shift = rng.uniform(0.84, 0.96, size=3)
        black_floor = float(rng.uniform(0.025, 0.065))
        white_ceil = float(rng.uniform(0.89, 0.96))
    elif style_roll < 0.65:
        # Moody / High-Contrast family: deep shadows + strong S-curve
        contrast = float(rng.uniform(0.12, 0.45))
        gamma_shift = rng.uniform(1.00, 1.15, size=3)
        black_floor = float(rng.uniform(0.0, 0.015))
        white_ceil = float(rng.uniform(0.93, 1.0))
    else:
        # Balanced cinematic / neutral
        contrast = float(rng.uniform(-0.05, 0.25))
        gamma_shift = rng.uniform(0.94, 1.06, size=3)
        black_floor = float(rng.uniform(0.0, 0.04))
        white_ceil = float(rng.uniform(0.92, 1.0))

    pivot = float(rng.uniform(0.42, 0.50))
    graded = _smooth_scurve(graded, strength=contrast, pivot=pivot)

    lift = rng.normal(0.0, 0.010, size=3)
    gain = 1.0 + rng.normal(0.0, 0.025, size=3)
    graded = np.clip(graded * gain + lift, 0.0, 1.0)
    graded = np.power(np.clip(graded, 1e-6, 1.0), np.clip(gamma_shift, 0.80, 1.20))

    # 5. Split-toning (shadow vs highlight tinting) & Hue-vs-Sat / Teal-Orange shift
    luma = 0.2126 * graded[..., 0] + 0.7152 * graded[..., 1] + 0.0722 * graded[..., 2]
    shadow_w = np.square(np.clip(1.0 - luma / 0.55, 0.0, 1.0))[..., None]
    high_w = np.square(np.clip((luma - 0.45) / 0.55, 0.0, 1.0))[..., None]
    shadow_tint = rng.normal(0.0, 0.04, size=3)
    shadow_tint -= shadow_tint.mean()
    high_tint = rng.normal(0.0, 0.04, size=3)
    high_tint -= high_tint.mean()
    graded = np.clip(graded + shadow_w * shadow_tint + high_w * high_tint, 0.0, 1.0)

    # Hue-dependent saturation & selective hue rotation (e.g. foliage->teal, skin->orange)
    hue, _, luma = _rgb_to_hue_sat_luma(graded)
    sat_global = float(np.clip(rng.normal(1.0, 0.22), 0.45, 1.45))
    # Harmonic hue-vs-sat modulation
    h_phase1 = float(rng.uniform(0, 2 * np.pi))
    h_amp1 = float(rng.uniform(-0.22, 0.22))
    sat_factor = np.clip(sat_global + h_amp1 * np.sin(2.0 * np.pi * hue + h_phase1), 0.25, 1.6)[..., None]

    # Subtle skin-protect / teal-orange style selective push
    if rng.random() < 0.45:
        orange_mask = np.exp(-np.square(((hue - 0.08 + 0.5) % 1.0 - 0.5) / 0.14))[..., None]
        teal_mask = np.exp(-np.square(((hue - 0.52 + 0.5) % 1.0 - 0.5) / 0.16))[..., None]
        graded = np.clip(
            graded + 0.03 * orange_mask * np.array([1.0, 0.2, -0.8]) + 0.03 * teal_mask * np.array([-0.7, 0.1, 0.8]),
            0.0,
            1.0,
        )

    luma = 0.2126 * graded[..., 0] + 0.7152 * graded[..., 1] + 0.0722 * graded[..., 2]
    luma_rgb = luma[..., None]
    graded = np.clip(luma_rgb + sat_factor * (graded - luma_rgb), 0.0, 1.0)

    # Optional monochrome B&W grade (~6% of synthetic LUTs)
    is_bw = force_monochrome if force_monochrome is not None else (rng.random() < 0.06)
    if is_bw:
        bw_weights = rng.dirichlet([2.2, 6.5, 1.3])
        mono = (graded * bw_weights).sum(axis=-1, keepdims=True)
        mono_tint = rng.normal(0.0, 0.015, size=3)
        graded = np.clip(mono + mono_tint, 0.0, 1.0)

    # 6. Apply archetype matte black floor lift & highlight ceiling rolloff
    if black_floor > 0.0 or white_ceil < 1.0:
        toe_tint = rng.normal(0.0, 0.008, size=3) if not is_bw else np.zeros(3)
        ceil_tint = rng.normal(0.0, 0.008, size=3) if not is_bw else np.zeros(3)
        lo = np.clip(black_floor + toe_tint, 0.0, 0.12)
        hi = np.clip(white_ceil + ceil_tint, 0.84, 1.0)
        graded = lo + graded * (hi - lo)

    return np.clip(graded, 0.0, 1.0).astype(np.float32)
