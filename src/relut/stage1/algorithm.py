"""Deterministic color-science and statistical algorithm for blind Log reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from relut.color.profiles import (
    AppleLog2Profile,
    LogProfile,
    expand_highlight_shoulder,
    linear_to_rec709_oetf,
    rec709_eotf_to_linear,
)


@dataclass
class DegradeParams:
    """Estimated inverse parameters produced by AlgorithmicDegrader for a clip."""

    black_floor: np.ndarray        # (3,) estimated LUT black floor lift
    white_ceiling: np.ndarray      # (3,) estimated LUT white ceiling
    shadow_cast: np.ndarray        # (3,) zero-mean shadow color cast to remove
    midtone_cast: np.ndarray       # (3,) zero-mean midtone cast to remove
    highlight_cast: np.ndarray     # (3,) zero-mean highlight cast to remove
    gamma_correction: float        # damped midtone gamma adjustment
    contrast_correction: float     # damped S-curve un-stretching
    saturation_scale: float        # subtle global saturation normalization
    shoulder_knee: float           # highlight shoulder knee in linear Rec.709
    is_monochrome: bool            # True when input clip has near-zero chroma
    stats_vector: np.ndarray       # (D,) compact summary features for AI sprinkles


def _smooth_scurve_inverse(x: np.ndarray, strength: float, pivot: float = 0.45) -> np.ndarray:
    """Apply smooth monotonic S-curve adjustment (positive strength = flatten contrast)."""
    if abs(strength) < 1e-4:
        return x
    k = float(np.clip(strength, -0.45, 0.45))
    x_c = np.clip(x, 0.0, 1.0)
    # Invert contrast by blending toward softened power curve around pivot
    p = max(0.55, 1.0 - 0.85 * k)
    lo = np.power(np.clip(x_c / max(pivot, 1e-4), 0.0, 1.0), p) * pivot
    hi = 1.0 - np.power(np.clip((1.0 - x_c) / max(1.0 - pivot, 1e-4), 0.0, 1.0), p) * (1.0 - pivot)
    return np.where(x_c <= pivot, lo, hi)


def compute_clip_statistics(frames: np.ndarray) -> np.ndarray:
    """Extract high-precision envelope, percentile, and shadow/highlight color features.

    Args:
        frames: (N, H, W, 3) or (H, W, 3) float32 graded Rec.709 RGB in [0, 1].
    Returns:
        1D float32 feature vector of length 86.
    """
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.size == 0:
        raise ValueError(f"Expected non-empty (N, H, W, 3) or (H, W, 3) frames, got {arr.shape}")
    arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    flat = arr.reshape(-1, 3).astype(np.float64)
    # Subsample deterministically if huge
    if flat.shape[0] > 32_000:
        step = flat.shape[0] // 32_000
        flat = flat[::step]

    luma = 0.2126 * flat[:, 0] + 0.7152 * flat[:, 1] + 0.0722 * flat[:, 2]
    chroma = np.max(flat, axis=1) - np.min(flat, axis=1)

    q_levels = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 98.0, 99.0, 99.5, 99.9]
    rgb_q = np.percentile(flat, q_levels, axis=0)  # (15, 3) -> 45
    luma_q = np.percentile(luma, q_levels)         # 15

    # Darkest 4% & brightest 10% (low-chroma subset for highlights)
    q_low = np.percentile(luma, 4.0)
    dark_mask = luma <= max(q_low, 1e-5)
    dark_mean = flat[dark_mask].mean(axis=0) if np.any(dark_mask) else flat.mean(axis=0)

    q_hi = np.percentile(luma, 88.0)
    hi_mask = luma >= q_hi
    if np.any(hi_mask):
        hi_pts = flat[hi_mask]
        hi_chr = chroma[hi_mask]
        chr_thresh = np.percentile(hi_chr, 45.0)
        neut_hi = hi_pts[hi_chr <= max(chr_thresh, 1e-4)]
        hi_mean = neut_hi.mean(axis=0) if len(neut_hi) > 0 else hi_pts.mean(axis=0)
    else:
        hi_mean = flat.mean(axis=0)

    mid_mask = (luma >= 0.20) & (luma <= 0.75)
    mid_pts = flat[mid_mask] if np.any(mid_mask) else flat
    mid_mean = mid_pts.mean(axis=0)
    # Shades-of-Gray Minkowski norm (p=6)
    sog = np.power(np.mean(np.power(np.maximum(mid_pts, 1e-4), 6.0), axis=0), 1.0 / 6.0)
    sog_cast = sog / max(np.mean(sog), 1e-6) - 1.0

    # Clipping & saturation summary
    frac_clip_hi = np.mean(np.max(flat, axis=1) > 0.96)
    frac_clip_lo = np.mean(np.min(flat, axis=1) < 0.02)
    mean_chroma = np.mean(chroma)
    p95_chroma = np.percentile(chroma, 95.0)
    mean_rgb = flat.mean(axis=0)
    std_rgb = flat.std(axis=0)

    # Spatial gradient energy (Gray-Edge proxy)
    dx = np.abs(arr[:, :, 1:, :] - arr[:, :, :-1, :]) if arr.shape[2] > 1 else None
    dy = np.abs(arr[:, 1:, :, :] - arr[:, :-1, :, :]) if arr.shape[1] > 1 else None
    if dx is not None and dy is not None:
        edge_mean = 0.5 * (dx.mean(axis=(0, 1, 2)) + dy.mean(axis=(0, 1, 2)))
    elif dx is not None:
        edge_mean = dx.mean(axis=(0, 1, 2))
    elif dy is not None:
        edge_mean = dy.mean(axis=(0, 1, 2))
    else:
        edge_mean = np.zeros(3, dtype=np.float64)
    edge_norm = edge_mean / max(np.mean(edge_mean), 1e-6) - 1.0

    vec = np.concatenate(
        [
            rgb_q.reshape(-1),           # 45
            luma_q,                      # 15
            dark_mean,                   # 3
            mid_mean,                    # 3
            hi_mean,                     # 3
            sog_cast,                    # 3
            edge_norm,                   # 3
            mean_rgb,                    # 3
            std_rgb,                     # 3
            np.array([frac_clip_hi, frac_clip_lo, mean_chroma, p95_chroma, float(luma_q[14] - luma_q[0])]),  # 5
        ]
    )
    return vec.astype(np.float32)  # 45+15+3+3+3+3+3+3+3+5 = 86


class AlgorithmicDegrader:
    """Deterministic color-science & statistical inverse Log estimator (Main Engine).

    Estimates global envelope recovery, 3-zone color constancy un-tinting, damped tone-curve
    normalization, and exact analytical inverse LogProfile conversion with C1 highlight shoulder
    expansion.
    """

    def __init__(
        self,
        profile: LogProfile | None = None,
        shoulder_knee: float = 0.90,
        cast_damping: float = 0.35,
        tone_damping: float = 0.0,
    ) -> None:
        self.profile = profile or AppleLog2Profile()
        self.shoulder_knee = shoulder_knee
        self.cast_damping = cast_damping
        self.tone_damping = tone_damping

    def estimate_params(self, frames: np.ndarray) -> DegradeParams:
        """Estimate deterministic de-grading parameters from graded Rec.709 frames (N, H, W, 3)."""
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.size == 0:
            raise ValueError(f"Expected non-empty (N, H, W, 3) or (H, W, 3) frames, got {arr.shape}")
        arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        stats = compute_clip_statistics(arr)

        flat = arr.reshape(-1, 3).astype(np.float64)
        if flat.shape[0] > 120_000:
            flat = flat[:: flat.shape[0] // 120_000]
        luma = 0.2126 * flat[:, 0] + 0.7152 * flat[:, 1] + 0.0722 * flat[:, 2]
        chroma = np.max(flat, axis=1) - np.min(flat, axis=1)

        p95_chroma = float(np.percentile(chroma, 95.0))
        is_mono = p95_chroma < 0.04

        # 1. Conservative scalar envelope recovery: detect lifted matte black floor & capped ceiling
        p01 = np.percentile(flat, 0.1, axis=0)
        p98 = np.percentile(flat, 98.0, axis=0)
        p995 = np.percentile(flat, 99.5, axis=0)
        p999 = np.percentile(flat, 99.9, axis=0)

        # Scalar minimum across RGB prevents injecting hue shifts on high-key clips
        min_floor = float(np.min(p01))
        scalar_floor = np.clip((min_floor - 0.010) * 0.55, 0.0, 0.045) if min_floor > 0.015 else 0.0
        black_floor = np.full(3, scalar_floor, dtype=np.float64)

        # Detect highlight ceiling compression via median across channels (prevents 1 clipped blue
        # channel from masking a 0.94 ceiling) while requiring bright scene peaks (p995 > 0.82)
        med_ceil = float(np.median(p999))
        is_capped = (med_ceil < 0.965) and (float(np.median(p999 - p98)) < 0.05) and (float(np.median(p995)) > 0.82)
        scalar_ceil = float(np.clip(med_ceil + 0.008, 0.88, 1.0)) if is_capped else 1.0
        white_ceiling = np.full(3, scalar_ceil, dtype=np.float64)

        # Normalized preview after envelope stretch for cast/tone estimation
        env_span = np.maximum(white_ceiling - black_floor, 0.55)
        norm_flat = np.clip((flat - black_floor) / env_span, 0.0, 1.0)
        norm_luma = 0.2126 * norm_flat[:, 0] + 0.7152 * norm_flat[:, 1] + 0.0722 * norm_flat[:, 2]
        norm_chroma = np.max(norm_flat, axis=1) - np.min(norm_flat, axis=1)

        # 2. 3-Zone color constancy cast estimation (disabled for monochrome input)
        if is_mono:
            shadow_cast = np.zeros(3, dtype=np.float64)
            midtone_cast = np.zeros(3, dtype=np.float64)
            highlight_cast = np.zeros(3, dtype=np.float64)
        else:
            # Shadow neutrality (darkest 5% above floor)
            s_thresh = float(np.percentile(norm_luma, 5.0))
            s_mask = norm_luma <= max(s_thresh, 0.03)
            s_mean = norm_flat[s_mask].mean(axis=0) if np.any(s_mask) else np.zeros(3)
            shadow_cast = (s_mean - np.mean(s_mean)) * self.cast_damping

            # Highlight neutrality (brightest 12%, lowest 45% chroma to avoid sky tint removal)
            h_thresh = float(np.percentile(norm_luma, 88.0))
            h_mask = norm_luma >= h_thresh
            if np.any(h_mask):
                h_pts = norm_flat[h_mask]
                h_chr = norm_chroma[h_mask]
                hc_thresh = float(np.percentile(h_chr, 45.0))
                h_neut = h_pts[h_chr <= max(hc_thresh, 1e-4)]
                h_mean = h_neut.mean(axis=0) if len(h_neut) > 0 else h_pts.mean(axis=0)
                highlight_cast = (h_mean - np.mean(h_mean)) * (self.cast_damping * 0.85)
            else:
                highlight_cast = np.zeros(3, dtype=np.float64)

            # Midtone Shades-of-Gray + Gray-World blend (heavily damped to protect scene warmth/coolness)
            m_mask = (norm_luma >= 0.20) & (norm_luma <= 0.75)
            m_pts = norm_flat[m_mask] if np.any(m_mask) else norm_flat
            sog = np.power(np.mean(np.power(np.maximum(m_pts, 1e-4), 6.0), axis=0), 1.0 / 6.0)
            gw = m_pts.mean(axis=0)
            mid_est = 0.5 * (sog / max(np.mean(sog), 1e-6)) + 0.5 * (gw / max(np.mean(gw), 1e-6))
            midtone_cast = (mid_est - 1.0) * (self.cast_damping * 0.55)

        # 3. Damped tone & contrast normalization toward canonical Apple Log 2 -> Rec.709 statistics
        lp15, lp50, lp85 = np.percentile(norm_luma, [15.0, 50.0, 85.0])
        target_p50 = 0.44
        if lp50 > 0.08 and lp50 < 0.92:
            raw_gamma = np.log(target_p50) / np.log(np.clip(lp50, 0.08, 0.92))
            gamma_corr = float(np.clip(1.0 + self.tone_damping * (raw_gamma - 1.0), 0.82, 1.22))
        else:
            gamma_corr = 1.0

        iqr = float(lp85 - lp15)
        target_iqr = 0.58
        contrast_corr = float(np.clip(self.tone_damping * (iqr - target_iqr), -0.25, 0.25))

        # 4. Subtle saturation sanity bound
        sat_scale = 1.0
        if not is_mono:
            mean_chr = float(np.mean(norm_chroma))
            if mean_chr > 0.26:
                sat_scale = float(np.clip(1.0 - 0.35 * (mean_chr - 0.26), 0.85, 1.0))

        return DegradeParams(
            black_floor=black_floor.astype(np.float32),
            white_ceiling=white_ceiling.astype(np.float32),
            shadow_cast=np.clip(shadow_cast, -0.08, 0.08).astype(np.float32),
            midtone_cast=np.clip(midtone_cast, -0.15, 0.15).astype(np.float32),
            highlight_cast=np.clip(highlight_cast, -0.08, 0.08).astype(np.float32),
            gamma_correction=gamma_corr,
            contrast_correction=contrast_corr,
            saturation_scale=sat_scale,
            shoulder_knee=self.shoulder_knee,
            is_monochrome=is_mono,
            stats_vector=stats,
        )

    def reconstruct_canonical_709(self, frames: np.ndarray, params: DegradeParams) -> np.ndarray:
        """Apply estimated inverse envelope, 3-zone un-tinting, and tone curve -> canonical Rec.709."""
        y = np.clip(np.nan_to_num(np.asarray(frames, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        span = np.maximum(params.white_ceiling - params.black_floor, 0.55)
        c = np.clip((y - params.black_floor) / span, 0.0, 1.0)

        # 3-zone color cast removal
        luma = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
        w_shad = np.square(np.clip(1.0 - luma / 0.45, 0.0, 1.0))[..., None]
        w_high = np.square(np.clip((luma - 0.55) / 0.45, 0.0, 1.0))[..., None]
        c = c - w_shad * params.shadow_cast - w_high * params.highlight_cast
        c = c / np.maximum(1.0 + params.midtone_cast, 0.6)
        c = np.clip(c, 0.0, 1.0)

        # Damped contrast & midtone gamma un-mapping
        c = _smooth_scurve_inverse(c, strength=params.contrast_correction, pivot=0.45)
        if abs(params.gamma_correction - 1.0) > 1e-4:
            c = np.power(np.clip(c, 1e-6, 1.0), params.gamma_correction)

        # Envelope-coupled tonal un-lift / un-crush when highlight ceiling compression is detected
        min_f = float(np.min(params.black_floor))
        max_c = float(np.max(params.white_ceiling))
        if max_c < 0.965 and self.profile.name != "rec709":
            env_gamma = 1.12 if min_f > 0.012 else 0.82
            c = np.power(np.clip(c, 1e-6, 1.0), env_gamma)

        # Saturation normalization
        if abs(params.saturation_scale - 1.0) > 1e-4:
            luma_c = (0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2])[..., None]
            c = luma_c + params.saturation_scale * (c - luma_c)

        return np.clip(c, 0.0, 1.0).astype(np.float32)

    def reconstruct_log(
        self,
        frames: np.ndarray,
        params: DegradeParams | None = None,
    ) -> tuple[np.ndarray, DegradeParams]:
        """Reconstruct normalized Log footage [0, 1] from graded Rec.709 frames."""
        p = params if params is not None else self.estimate_params(frames)
        canon_709 = self.reconstruct_canonical_709(frames, p)
        x_log = self.profile.from_canonical_rec709(
            canon_709,
            shoulder_knee=p.shoulder_knee,
        )
        return np.clip(x_log, 0.0, 1.0).astype(np.float32), p
