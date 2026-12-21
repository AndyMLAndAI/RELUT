"""LUT diagnostics, niche-hue hunting, family harmonization, smoothing, and visual comparison sheets."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from relut.color.cube_io import CubeLUT, apply_lut_tetrahedral, load_cube, save_cube
from relut.color.lut_edit import _hsv_to_rgb, _rgb_to_hsv
from relut.color.profiles import delta_e_2000
from relut.video.io import sample_frames

HUE_SECTORS_12: tuple[tuple[str, float], ...] = (
    ("reds", 0.0),
    ("oranges", 30.0),
    ("yellows", 60.0),
    ("yellow_greens", 90.0),
    ("greens", 120.0),
    ("aquas", 150.0),
    ("cyans", 180.0),
    ("azure", 210.0),
    ("blues", 240.0),
    ("violets", 270.0),
    ("magentas", 300.0),
    ("pinks", 330.0),
)

_SECTOR_NAME_TO_DEG: dict[str, float] = {name: deg for name, deg in HUE_SECTORS_12}


def _circular_dist_deg(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    return np.abs(((np.asarray(a) - np.asarray(b) + 180.0) % 360.0) - 180.0)


def _circular_diff_deg(target: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Signed shortest angle target - ref in [-180, 180)."""
    return ((target - ref + 180.0) % 360.0) - 180.0


def _identity_lattice(size: int) -> np.ndarray:
    g = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([rr, gg, bb], axis=-1)


def _luma709(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _classify_coverage(pixel_pct: float) -> str:
    if pixel_pct < 0.15:
        return "absent"
    if pixel_pct < 1.5:
        return "niche"
    if pixel_pct < 5.0:
        return "low"
    return "strong"


def analyze_footage_hue_distribution(
    footage_paths: list[str | Path],
    num_frames_per_clip: int = 24,
    max_width: int = 320,
    min_sat: float = 0.12,
) -> dict:
    """Audit 12-sector color coverage across one or more videos/images to spot niche/missing hues."""
    if not footage_paths:
        raise ValueError("footage_paths must contain at least one video or image path")
    if num_frames_per_clip < 1:
        raise ValueError(f"num_frames_per_clip must be >= 1, got {num_frames_per_clip}")
    if max_width < 2:
        raise ValueError(f"max_width must be >= 2, got {max_width}")

    all_h: list[np.ndarray] = []
    all_s: list[np.ndarray] = []
    all_l: list[np.ndarray] = []
    clip_summaries: list[dict] = []

    for fp in footage_paths:
        frames, indices, info = sample_frames(fp, num_frames=num_frames_per_clip, max_width=max_width, bit_depth=8)
        hue, sat, _ = _rgb_to_hsv(frames)
        luma = _luma709(frames)
        h_f = hue.reshape(-1)
        s_f = sat.reshape(-1)
        l_f = luma.reshape(-1)
        all_h.append(h_f)
        all_s.append(s_f)
        all_l.append(l_f)
        clip_summaries.append(
            {
                "path": str(fp),
                "resolution": f"{info.width}x{info.height}",
                "frames_sampled": len(indices),
                "mean_sat": round(float(np.mean(s_f)), 4),
                "luma_p5_p50_p95": [
                    round(float(np.percentile(l_f, 5)), 4),
                    round(float(np.percentile(l_f, 50)), 4),
                    round(float(np.percentile(l_f, 95)), 4),
                ],
            }
        )

    h_cat = np.concatenate(all_h)
    s_cat = np.concatenate(all_s)
    l_cat = np.concatenate(all_l)
    sat_mask = s_cat >= min_sat

    sectors: dict[str, dict] = {}
    sparse_hues: list[str] = []
    absent_hues: list[str] = []
    strong_hues: list[str] = []

    for name, center in HUE_SECTORS_12:
        m = sat_mask & (_circular_dist_deg(h_cat, center) < 15.0)
        pct = float(np.mean(m) * 100.0)
        status = _classify_coverage(pct)
        entry: dict = {
            "center_hue_deg": center,
            "pixel_pct": round(pct, 3),
            "status": status,
        }
        if np.any(m):
            entry["mean_sat"] = round(float(np.mean(s_cat[m])), 4)
            entry["mean_luma"] = round(float(np.mean(l_cat[m])), 4)
        sectors[name] = entry
        if status == "absent":
            absent_hues.append(name)
        elif status in ("niche", "low"):
            sparse_hues.append(name)
        else:
            strong_hues.append(name)

    return {
        "clips": clip_summaries,
        "total_pixels_analyzed": int(h_cat.shape[0]),
        "neutral_pixel_pct": round(float(np.mean(~sat_mask) * 100.0), 2),
        "global_mean_sat": round(float(np.mean(s_cat)), 4),
        "strong_hues": strong_hues,
        "sparse_hues": sparse_hues,
        "absent_hues": absent_hues,
        "sectors": sectors,
    }


def find_frames_with_hue(
    footage_path: str | Path,
    target_hue_deg: float,
    hue_width_deg: float = 30.0,
    min_sat: float = 0.12,
    max_scan_frames: int = 36,
    top_k: int = 5,
    max_width: int = 320,
) -> dict:
    """Locate frame indices in a video/image where a target niche hue appears most strongly."""
    if hue_width_deg <= 0.0:
        raise ValueError(f"hue_width_deg must be > 0, got {hue_width_deg}")
    if max_scan_frames < 1:
        raise ValueError(f"max_scan_frames must be >= 1, got {max_scan_frames}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    frames, indices, info = sample_frames(
        footage_path,
        num_frames=max_scan_frames,
        max_width=max_width,
        bit_depth=8,
    )
    half_w = hue_width_deg * 0.5
    scored: list[dict] = []
    for i, fidx in enumerate(indices):
        img = frames[i]
        hue, sat, _ = _rgb_to_hsv(img)
        m = (sat >= min_sat) & (_circular_dist_deg(hue, target_hue_deg) <= half_w)
        pct = float(np.mean(m) * 100.0)
        mean_rgb = [round(float(x), 4) for x in img[m].mean(axis=0)] if np.any(m) else None
        mean_sat = round(float(sat[m].mean()), 4) if np.any(m) else 0.0
        # Rank combining pixel coverage and chroma purity
        score = pct * (0.5 + mean_sat)
        scored.append(
            {
                "frame_index": int(fidx),
                "timestamp_s": round(float(fidx / max(info.fps, 1.0)), 2) if not info.is_image else 0.0,
                "pixel_pct": round(pct, 3),
                "mean_sat": mean_sat,
                "mean_rgb": mean_rgb,
                "score": round(score, 4),
            }
        )

    scored.sort(key=lambda r: r["score"], reverse=True)
    return {
        "footage_path": str(footage_path),
        "target_hue_deg": float(target_hue_deg % 360.0),
        "frames_scanned": len(indices),
        "best_frames": scored[:top_k],
    }


def diagnose_lut_cohesion(
    cube_path: str | Path,
    footage_paths: list[str | Path] | None = None,
    num_frames_per_clip: int = 16,
) -> dict:
    """Comprehensive health, smoothness, neutral-axis, and color-family cohesion audit for a .cube LUT."""
    lut = load_cube(cube_path)
    t = lut.table
    n = lut.size
    ident = _identity_lattice(n)

    # 1. Smoothness (2nd-order Laplacian finite differences along R, G, B)
    d2_list = []
    if n >= 3:
        d2_list.append(np.linalg.norm(t[:-2, :, :] - 2.0 * t[1:-1, :, :] + t[2:, :, :], axis=-1).ravel())
        d2_list.append(np.linalg.norm(t[:, :-2, :] - 2.0 * t[:, 1:-1, :] + t[:, 2:, :], axis=-1).ravel())
        d2_list.append(np.linalg.norm(t[:, :, :-2] - 2.0 * t[:, :, 1:-1] + t[:, :, 2:], axis=-1).ravel())
        d2_all = np.concatenate(d2_list)
        lap_mean = float(np.mean(d2_all))
        lap_p99 = float(np.percentile(d2_all, 99.0))
    else:
        lap_mean, lap_p99 = 0.0, 0.0

    # 2. Neutral axis diagonal drift & monotonicity
    diag_idx = np.arange(n)
    diag = t[diag_idx, diag_idx, diag_idx]  # (N, 3)
    diag_luma = _luma709(diag)
    diag_chroma = np.max(diag, axis=1) - np.min(diag, axis=1)
    luma_steps = np.diff(diag_luma)
    inversions = int(np.sum(luma_steps < -0.015))
    neutral_drift_mean = float(np.mean(diag_chroma))
    neutral_drift_max = float(np.max(diag_chroma))

    steps = np.linspace(0.0, 1.0, n)
    sh_c = float(np.mean(diag_chroma[steps <= 0.28]))
    mid_c = float(np.mean(diag_chroma[(steps > 0.28) & (steps < 0.72)]))
    hi_c = float(np.mean(diag_chroma[steps >= 0.72]))

    # 3. Gamut clipping fraction
    clipped_lo = float(np.mean(np.min(t, axis=-1) <= 1e-5) * 100.0)
    clipped_hi = float(np.mean(np.max(t, axis=-1) >= 1.0 - 1e-5) * 100.0)

    # 4. 12-sector color-family behavior relative to identity
    in_h, in_s, _ = _rgb_to_hsv(ident)
    out_h, out_s, _ = _rgb_to_hsv(t)
    in_l = _luma709(ident)
    out_l = _luma709(t)
    hue_delta = _circular_diff_deg(out_h, in_h)

    footage_cov = None
    if footage_paths:
        footage_cov = analyze_footage_hue_distribution(footage_paths, num_frames_per_clip=num_frames_per_clip)

    raw_sectors: dict[str, dict] = {}
    sat_ratios: list[float] = []
    luma_shifts: list[float] = []
    hue_shifts: list[float] = []
    sector_weights: list[float] = []

    for name, center in HUE_SECTORS_12:
        m = (in_s > 0.18) & (_circular_dist_deg(in_h, center) < 15.0)
        if not np.any(m):
            continue
        sr = float(np.median(out_s[m] / np.maximum(in_s[m], 1e-4)))
        ls = float(np.median(out_l[m] - in_l[m]))
        hs = float(np.median(hue_delta[m]))
        cov_pct = footage_cov["sectors"][name]["pixel_pct"] if footage_cov else None
        cov_status = footage_cov["sectors"][name]["status"] if footage_cov else "unknown"
        w = max(cov_pct, 0.25) if cov_pct is not None else 1.0

        raw_sectors[name] = {
            "center_hue_deg": center,
            "hue_shift_deg": round(hs, 2),
            "sat_ratio": round(sr, 3),
            "luma_shift": round(ls, 4),
            "footage_pixel_pct": round(cov_pct, 3) if cov_pct is not None else None,
            "footage_status": cov_status,
        }
        sat_ratios.append(sr)
        luma_shifts.append(ls)
        hue_shifts.append(hs)
        sector_weights.append(w)

    # Family median reference (weighted by footage presence when available)
    if sat_ratios:
        med_sat_ratio = float(np.median(sat_ratios))
        med_luma_shift = float(np.median(luma_shifts))
        # Circular median approximation via mean unit vector
        ang_rad = np.radians(hue_shifts)
        w_arr = np.asarray(sector_weights, dtype=np.float64)
        mean_vec_x = float(np.sum(w_arr * np.cos(ang_rad)))
        mean_vec_y = float(np.sum(w_arr * np.sin(ang_rad)))
        dom_hue_shift = float(np.degrees(np.arctan2(mean_vec_y, mean_vec_x)))
    else:
        med_sat_ratio, med_luma_shift, dom_hue_shift = 1.0, 0.0, 0.0

    outlier_sectors: list[str] = []
    outlier_penalties: list[float] = []
    for name, info in raw_sectors.items():
        d_sat = abs(info["sat_ratio"] - med_sat_ratio)
        d_lum = abs(info["luma_shift"] - med_luma_shift)
        d_hue = float(_circular_dist_deg(info["hue_shift_deg"], dom_hue_shift))
        # Normalize combined departure from family style
        o_score = (d_sat / 0.35) + (d_lum / 0.12) + (d_hue / 28.0)
        info["family_outlier_score"] = round(o_score, 3)
        outlier_penalties.append(o_score)
        if o_score >= 1.65:
            outlier_sectors.append(name)

    # 5. Compute overall cohesion score (0 - 100)
    pen_smooth = min(22.0, max(0.0, (lap_p99 - 0.035) * 260.0) + max(0.0, (lap_mean - 0.012) * 500.0))
    pen_inv = min(25.0, inversions * 8.0)
    pen_neutral = min(15.0, max(0.0, (mid_c - 0.035) * 220.0))
    pen_outliers = min(25.0, max(0.0, (float(np.mean(outlier_penalties)) - 0.8) * 14.0)) if outlier_penalties else 0.0
    pen_clip = min(13.0, max(0.0, (clipped_lo + clipped_hi - 18.0) * 0.4))
    cohesion_score = round(max(0.0, min(100.0, 100.0 - pen_smooth - pen_inv - pen_neutral - pen_outliers - pen_clip)), 2)

    issues: list[str] = []
    recs: list[str] = []
    if inversions > 0:
        issues.append(f"Neutral axis has {inversions} tone inversion(s) (risk of posterization/solarization).")
        recs.append("Run smooth_lut(sigma=0.7, blend=0.5) to eliminate neutral tone inversions.")
    if lap_p99 > 0.06:
        issues.append(f"Elevated 3D LUT roughness (Laplacian p99={lap_p99:.4f}) can cause banding/seams.")
        recs.append("Apply smooth_lut(sigma=0.6, blend=0.45, preserve_endpoints=True).")
    if mid_c > 0.045:
        issues.append(f"Midtone neutral-axis color cast detected (chroma={mid_c:.4f}).")
        recs.append("Use clean_lut_neutrals(strength=0.5, shadows_preserve=0.6, highlights_preserve=0.6).")
    if outlier_sectors:
        issues.append(f"Outlier color sectors depart from LUT family: {', '.join(outlier_sectors)}.")
        recs.append("Run harmonize_lut(strength=0.6, protect_skin=True) and inspect niche frames.")
    if footage_cov and (footage_cov["sparse_hues"] or footage_cov["absent_hues"]):
        missing = footage_cov["absent_hues"] + footage_cov["sparse_hues"]
        issues.append(f"Under-represented hues in source footage: {', '.join(missing[:6])}.")
        recs.append("Use find_niche_color_frames on sparse hues, render comparison sheets, and polish gently.")
    if not issues:
        recs.append("LUT looks smooth and cohesive; perform final visual side-by-side verification before shipping.")

    return {
        "cube_path": str(cube_path),
        "size": n,
        "title": lut.title,
        "cohesion_score": cohesion_score,
        "smoothness": {"laplacian_mean": round(lap_mean, 5), "laplacian_p99": round(lap_p99, 5)},
        "neutral_axis": {
            "inversions": inversions,
            "drift_mean": round(neutral_drift_mean, 4),
            "drift_max": round(neutral_drift_max, 4),
            "shadow_chroma": round(sh_c, 4),
            "midtone_chroma": round(mid_c, 4),
            "highlight_chroma": round(hi_c, 4),
        },
        "clipping_pct": {"shadows_zero": round(clipped_lo, 2), "highlights_one": round(clipped_hi, 2)},
        "family_reference": {
            "dominant_hue_shift_deg": round(dom_hue_shift, 2),
            "median_sat_ratio": round(med_sat_ratio, 3),
            "median_luma_shift": round(med_luma_shift, 4),
        },
        "outlier_sectors": outlier_sectors,
        "sectors": raw_sectors,
        "issues": issues,
        "recommended_next_steps": recs,
    }


def smooth_lut_3d(
    cube_path: str | Path,
    out_cube_path: str | Path,
    sigma: float = 0.6,
    blend: float = 0.5,
    preserve_endpoints: bool = True,
) -> CubeLUT:
    """Apply channel-wise 3D Gaussian smoothing to remove micro-kinks and banding."""
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if not (0.0 <= blend <= 1.0):
        raise ValueError(f"blend must be in [0, 1], got {blend}")

    lut = load_cube(cube_path)
    t = lut.table.astype(np.float32)
    smoothed = gaussian_filter(t, sigma=(sigma, sigma, sigma, 0.0), mode="nearest")
    out = np.clip((1.0 - blend) * t + blend * smoothed, 0.0, 1.0).astype(np.float32)
    if preserve_endpoints:
        out[0, 0, 0] = t[0, 0, 0]
        out[-1, -1, -1] = t[-1, -1, -1]

    comments = lut.comments + (f"# Smoothed (sigma={sigma:.2f}, blend={blend:.2f})",)
    save_cube(
        out_cube_path,
        out,
        title=lut.title,
        comments=comments,
        domain_min=lut.domain_min,
        domain_max=lut.domain_max,
    )
    return CubeLUT(table=out, title=lut.title, domain_min=lut.domain_min, domain_max=lut.domain_max, comments=comments)


def anchor_lut_neutral_axis(
    cube_path: str | Path,
    out_cube_path: str | Path,
    strength: float = 0.5,
    shadows_preserve: float = 0.5,
    highlights_preserve: float = 0.5,
) -> CubeLUT:
    """Gently remove accidental color casts from grays/whites/blacks while keeping creative split-tone."""
    if not (0.0 <= strength <= 1.0):
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if not (0.0 <= shadows_preserve <= 1.0):
        raise ValueError(f"shadows_preserve must be in [0, 1], got {shadows_preserve}")
    if not (0.0 <= highlights_preserve <= 1.0):
        raise ValueError(f"highlights_preserve must be in [0, 1], got {highlights_preserve}")

    lut = load_cube(cube_path)
    t = lut.table.astype(np.float32)
    ident = _identity_lattice(lut.size)
    _, in_s, _ = _rgb_to_hsv(ident)
    in_l = _luma709(ident)

    # Affect strictly near-neutral lattice points
    w_neutral = np.exp(-np.square(in_s / 0.14))
    w_sh = np.square(np.clip(1.0 - in_l / 0.35, 0.0, 1.0))
    w_hi = np.square(np.clip((in_l - 0.65) / 0.35, 0.0, 1.0))
    zone_keep = 1.0 - np.clip(shadows_preserve * w_sh + highlights_preserve * w_hi, 0.0, 1.0)
    w = (strength * w_neutral * zone_keep)[..., None].astype(np.float32)

    out_l = _luma709(t)[..., None]
    out = np.clip(t * (1.0 - w) + out_l * w, 0.0, 1.0).astype(np.float32)

    comments = lut.comments + (f"# Neutral axis anchored (strength={strength:.2f})",)
    save_cube(
        out_cube_path,
        out,
        title=lut.title,
        comments=comments,
        domain_min=lut.domain_min,
        domain_max=lut.domain_max,
    )
    return CubeLUT(table=out, title=lut.title, domain_min=lut.domain_min, domain_max=lut.domain_max, comments=comments)


def harmonize_lut_family(
    cube_path: str | Path,
    out_cube_path: str | Path,
    strength: float = 0.6,
    protect_skin: bool = True,
    smooth_strength: float = 0.2,
    anchor_sectors: list[str] | None = None,
) -> CubeLUT:
    """Pull outlier/sparse hue sectors smoothly into the LUT's cohesive color family.

    Protects neutral tones and (optionally) skin tones (~15-45 deg) so every color looks
    like it belongs to the same filmic grade without breaking natural skin.
    """
    if not (0.0 <= strength <= 1.0):
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if not (0.0 <= smooth_strength <= 1.0):
        raise ValueError(f"smooth_strength must be in [0, 1], got {smooth_strength}")

    lut = load_cube(cube_path)
    t = lut.table.astype(np.float32)
    n = lut.size
    ident = _identity_lattice(n)

    in_h, in_s, in_v = _rgb_to_hsv(ident)
    out_h, out_s, out_v = _rgb_to_hsv(t)
    hue_shift = _circular_diff_deg(out_h, in_h)
    sat_ratio = out_s / np.maximum(in_s, 1e-4)
    val_ratio = out_v / np.maximum(in_v, 1e-4)

    # Identify anchor sectors defining the intended look family
    if anchor_sectors:
        valid_anchors = [s.lower().strip() for s in anchor_sectors if s.lower().strip() in _SECTOR_NAME_TO_DEG]
        if not valid_anchors:
            raise ValueError(f"No valid anchor sectors in {anchor_sectors}. Valid: {list(_SECTOR_NAME_TO_DEG)}")
        centers = [_SECTOR_NAME_TO_DEG[s] for s in valid_anchors]
        anchor_mask = np.zeros_like(in_s, dtype=bool)
        for c in centers:
            anchor_mask |= (in_s > 0.20) & (_circular_dist_deg(in_h, c) < 20.0)
    else:
        anchor_mask = in_s > 0.22

    if not np.any(anchor_mask):
        anchor_mask = in_s > 0.10

    ref_sat_ratio = float(np.median(sat_ratio[anchor_mask]))
    ref_val_ratio = float(np.median(val_ratio[anchor_mask]))
    ang_rad = np.radians(hue_shift[anchor_mask])
    ref_hue_shift = float(np.degrees(np.arctan2(np.mean(np.sin(ang_rad)), np.mean(np.cos(ang_rad)))))

    # Smooth C1 soft-thresholding (no hard deadzone kinks!) pulling outliers toward family consensus
    def _soft_excess(err: np.ndarray, width: float) -> np.ndarray:
        e2 = np.square(err)
        return err * (e2 / (e2 + width * width))

    dh_from_ref = _circular_diff_deg(hue_shift, ref_hue_shift)
    excess_h = _soft_excess(dh_from_ref, 22.0)
    target_h = (out_h - strength * 0.65 * excess_h) % 360.0

    sr_err = sat_ratio - ref_sat_ratio
    excess_s = _soft_excess(sr_err, 0.25)
    target_sr = np.maximum(0.05, sat_ratio - strength * 0.65 * excess_s)
    target_s = np.clip(target_sr * in_s, 0.0, 1.0)

    vr_err = val_ratio - ref_val_ratio
    excess_v = _soft_excess(vr_err, 0.22)
    target_vr = np.maximum(0.05, val_ratio - strength * 0.40 * excess_v)
    target_v = np.clip(target_vr * in_v, 0.0, 1.0)

    # Mask: protect grays/neutrals and optionally skin tones (~15-45 deg)
    w_sat = np.clip((in_s - 0.12) / 0.22, 0.0, 1.0)
    w_sat = w_sat * w_sat * (3.0 - 2.0 * w_sat)  # smoothstep
    w_skin = np.ones_like(w_sat)
    if protect_skin:
        d_skin = _circular_dist_deg(in_h, 28.0)
        skin_mask = np.exp(-0.5 * np.square(d_skin / 16.0)) * np.clip((0.75 - in_s) / 0.35, 0.0, 1.0)
        w_skin = 1.0 - 0.85 * skin_mask
    w = (w_sat * w_skin).astype(np.float32)

    new_h = (out_h + w * _circular_diff_deg(target_h, out_h)) % 360.0
    new_s = np.clip(out_s + w * (target_s - out_s), 0.0, 1.0)
    new_v = np.clip(out_v + w * (target_v - out_v), 0.0, 1.0)
    harmonized = _hsv_to_rgb(new_h, new_s, new_v)

    # Smooth the residual delta gently so we remove harmonization seams without flattening the base look
    if smooth_strength > 0.0:
        delta = harmonized - t
        delta_sm = gaussian_filter(delta, sigma=(0.85, 0.85, 0.85, 0.0), mode="nearest")
        base_sm = gaussian_filter(t, sigma=(0.60, 0.60, 0.60, 0.0), mode="nearest")
        base_blended = (1.0 - smooth_strength) * t + smooth_strength * base_sm
        harmonized = np.clip(base_blended + delta_sm, 0.0, 1.0)

    harmonized[0, 0, 0] = t[0, 0, 0]
    harmonized[-1, -1, -1] = t[-1, -1, -1]
    harmonized = harmonized.astype(np.float32)

    comments = lut.comments + (f"# Family harmonized (strength={strength:.2f}, protect_skin={protect_skin})",)
    save_cube(
        out_cube_path,
        harmonized,
        title=lut.title,
        comments=comments,
        domain_min=lut.domain_min,
        domain_max=lut.domain_max,
    )
    return CubeLUT(
        table=harmonized,
        title=lut.title,
        domain_min=lut.domain_min,
        domain_max=lut.domain_max,
        comments=comments,
    )


def compare_luts(cube_a_path: str | Path, cube_b_path: str | Path) -> dict:
    """Compare two .cube LUT iterations quantitatively (DeltaE2000, MAE, smoothness, per-sector shifts)."""
    a = load_cube(cube_a_path)
    b = load_cube(cube_b_path)
    if a.size != b.size:
        raise ValueError(f"LUT sizes differ: {a.size} vs {b.size}")

    ta, tb = a.table, b.table
    diff = np.abs(tb - ta)
    mae = float(np.mean(diff))
    max_diff = float(np.max(diff))
    flat_a = ta.reshape(-1, 3)
    flat_b = tb.reshape(-1, 3)
    if flat_a.shape[0] > 12_000:
        step = flat_a.shape[0] // 12_000
        flat_a = flat_a[::step]
        flat_b = flat_b[::step]
    de = delta_e_2000(flat_a, flat_b)

    ident = _identity_lattice(a.size)
    in_h, in_s, _ = _rgb_to_hsv(ident)
    ah, asat, _ = _rgb_to_hsv(ta)
    bh, bsat, _ = _rgb_to_hsv(tb)
    al = _luma709(ta)
    bl = _luma709(tb)

    sector_deltas = {}
    for name, center in HUE_SECTORS_12:
        m = (in_s > 0.18) & (_circular_dist_deg(in_h, center) < 15.0)
        if np.any(m):
            sector_deltas[name] = {
                "hue_shift_delta_deg": round(float(np.median(_circular_diff_deg(bh[m], ah[m]))), 2),
                "sat_delta": round(float(np.median(bsat[m] - asat[m])), 4),
                "luma_delta": round(float(np.median(bl[m] - al[m])), 4),
            }

    diag_a = diagnose_lut_cohesion(cube_a_path)
    diag_b = diagnose_lut_cohesion(cube_b_path)
    return {
        "cube_a": str(cube_a_path),
        "cube_b": str(cube_b_path),
        "mae": round(mae, 5),
        "max_abs_diff": round(max_diff, 5),
        "delta_e_2000_mean": round(float(np.mean(de)), 3),
        "delta_e_2000_p95": round(float(np.percentile(de, 95.0)), 3),
        "delta_e_2000_max": round(float(np.max(de)), 3),
        "cohesion_score_a": diag_a["cohesion_score"],
        "cohesion_score_b": diag_b["cohesion_score"],
        "cohesion_delta": round(diag_b["cohesion_score"] - diag_a["cohesion_score"], 2),
        "sector_deltas": sector_deltas,
    }


def _label_panel(rgb_float: np.ndarray, title: str) -> np.ndarray:
    """Convert RGB [0, 1] panel to uint8 BGR with crisp dark header bar."""
    bgr = np.round(np.clip(rgb_float[..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    bar_h = 28
    bar = np.full((bar_h, bgr.shape[1], 3), (18, 22, 28), dtype=np.uint8)
    cv2.putText(bar, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (232, 237, 244), 1, cv2.LINE_AA)
    return np.vstack([bar, bgr])


def render_comparison_sheet(
    graded_path: str | Path,
    cube_path: str | Path,
    out_image_path: str | Path,
    frame_index: int = 0,
    profile_name: str = "apple_log_2",
    prev_cube_path: str | Path | None = None,
    target_hue_deg: float | None = None,
    hue_width_deg: float = 35.0,
    max_width: int = 640,
) -> dict:
    """Render a side-by-side PNG comparison sheet for visual inspection during LUT polishing."""
    from relut.color.profiles import get_log_profile
    from relut.stage1.algorithm import AlgorithmicDegrader

    if frame_index < 0:
        raise ValueError(f"frame_index must be >= 0, got {frame_index}")
    if max_width < 64:
        raise ValueError(f"max_width must be >= 64, got {max_width}")

    lut_curr = load_cube(cube_path)
    lut_prev = load_cube(prev_cube_path) if prev_cube_path is not None else None
    prof = get_log_profile(profile_name)
    algo = AlgorithmicDegrader(profile=prof)

    frames, _, info = sample_frames(
        graded_path,
        num_frames=1,
        max_width=max_width,
        bit_depth=16,
        frame_indices=[frame_index],
    )
    graded = frames[0]
    x_log, _ = algo.reconstruct_log(frames)
    curr_out = apply_lut_tetrahedral(lut_curr, x_log[0])

    # Optional niche-hue mask panel overlay for exact visual verification
    orig_panel = graded.copy()
    hue_stats = None
    if target_hue_deg is not None:
        h, s, _ = _rgb_to_hsv(graded)
        m = (s >= 0.12) & (_circular_dist_deg(h, target_hue_deg) <= hue_width_deg * 0.5)
        pct = float(np.mean(m) * 100.0)
        hue_stats = {
            "target_hue_deg": float(target_hue_deg % 360.0),
            "graded_pixel_pct": round(pct, 3),
            "graded_mean_rgb": [round(float(x), 4) for x in graded[m].mean(axis=0)] if np.any(m) else None,
            "current_lut_mean_rgb": [round(float(x), 4) for x in curr_out[m].mean(axis=0)] if np.any(m) else None,
        }
        # Draw crisp contour outline around matched niche-color regions
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bgr_tmp = np.round(np.clip(orig_panel[..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
        cv2.drawContours(bgr_tmp, contours, -1, (0, 255, 255), 1)
        orig_panel = bgr_tmp[..., ::-1].astype(np.float32) / 255.0

    panels = [_label_panel(orig_panel, f"Original Graded (f={frame_index})")]
    if lut_prev is not None:
        prev_out = apply_lut_tetrahedral(lut_prev, x_log[0])
        panels.append(_label_panel(prev_out, "Previous LUT"))
        panels.append(_label_panel(curr_out, "Current LUT"))
        # Amplified diff heatmap
        diff_mag = np.clip(np.mean(np.abs(curr_out - prev_out), axis=-1) * 6.0 * 255.0, 0.0, 255.0).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(diff_mag, cv2.COLORMAP_INFERNO)
        heat_rgb = heat_bgr[..., ::-1].astype(np.float32) / 255.0
        panels.append(_label_panel(heat_rgb, "Edit Diff x6"))
    else:
        panels.append(_label_panel(x_log[0], f"Reconstructed {prof.name}"))
        panels.append(_label_panel(curr_out, "Re-Graded via Current LUT"))

    sep = np.full((panels[0].shape[0], 4, 3), (38, 45, 56), dtype=np.uint8)
    row = panels[0]
    for p in panels[1:]:
        row = np.hstack([row, sep, p])

    out_p = Path(out_image_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_p), row):
        raise RuntimeError(f"Failed to write comparison sheet: {out_p}")

    roundtrip_mae = float(np.mean(np.abs(curr_out - graded)))
    return {
        "comparison_image": str(out_p),
        "source_resolution": f"{info.width}x{info.height}",
        "frame_index": int(frame_index),
        "panel_count": len(panels),
        "frame_roundtrip_accuracy_pct": round((1.0 - roundtrip_mae) * 100.0, 2),
        "niche_hue_stats": hue_stats,
    }


def _rgb_to_hex(rgb: np.ndarray) -> str:
    u8 = np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(int)
    return f"#{u8[0]:02X}{u8[1]:02X}{u8[2]:02X}"


def measure_hue_match(
    graded_frame: np.ndarray,
    log_frame: np.ndarray,
    lut: CubeLUT,
    target_hue_deg: float,
    hue_width_deg: float = 35.0,
    min_sat: float = 0.12,
) -> dict:
    """Measure exact HSV/RGB error on a target hue region and compute a safe suggested_edit."""
    pred = apply_lut_tetrahedral(lut, log_frame)
    gh, gs, gv = _rgb_to_hsv(graded_frame)
    m = (gs >= min_sat) & (_circular_dist_deg(gh, target_hue_deg) <= hue_width_deg * 0.5)
    pixel_pct = float(np.mean(m) * 100.0)
    if not np.any(m) or pixel_pct < 0.05:
        return {
            "target_hue_deg": round(float(target_hue_deg % 360.0), 1),
            "pixel_pct": round(pixel_pct, 3),
            "verdict": "NO_PIXELS",
            "summary": f"Fewer than 0.05% pixels matched hue {target_hue_deg:.0f}° ± {hue_width_deg*0.5:.0f}° on this frame.",
            "suggested_edit": None,
        }

    g_rgb = graded_frame[m].mean(axis=0)
    p_rgb = pred[m].mean(axis=0)
    ph, ps, pv = _rgb_to_hsv(pred)

    # Mean hue on matched pixels via circular vector mean
    g_rad = np.radians(gh[m])
    p_rad = np.radians(ph[m])
    g_hue = float(np.degrees(np.arctan2(np.mean(np.sin(g_rad)), np.mean(np.cos(g_rad)))) % 360.0)
    p_hue = float(np.degrees(np.arctan2(np.mean(np.sin(p_rad)), np.mean(np.cos(p_rad)))) % 360.0)
    hue_err = float(_circular_diff_deg(np.array([g_hue]), np.array([p_hue]))[0])

    g_sat = float(gs[m].mean())
    p_sat = float(ps[m].mean())
    sat_ratio = g_sat / max(p_sat, 1e-4)

    g_val = float(gv[m].mean())
    p_val = float(pv[m].mean())
    val_err = g_val - p_val

    rgb_mae = float(np.mean(np.abs(g_rgb - p_rgb)))
    matched = (abs(hue_err) < 3.5) and (0.93 <= sat_ratio <= 1.07) and (abs(val_err) < 0.025)

    # Damped safe step (80% correction, clamped to prevent banding/overshoot)
    sug_hue = round(float(np.clip(hue_err * 0.80, -18.0, 18.0)), 2)
    sug_sat = round(float(np.clip(1.0 + (sat_ratio - 1.0) * 0.80, 0.72, 1.35)), 3)
    sug_lum = round(float(np.clip(val_err * 0.80, -0.08, 0.08)), 4)

    # Compute the hue center in LUT-output space where the edit actually operates
    edit_center = round(float(p_hue % 360.0), 1)
    skin_warning = None
    if 12.0 <= edit_center <= 48.0:
        skin_warning = (
            f"target_hue_deg={edit_center}° overlaps the typical skin-tone band (15–45°). "
            "Check the skin row on the QA sheet after applying."
        )
    verdict = "MATCHED" if matched else "ADJUST"
    summary = (
        f"Hue {target_hue_deg:.0f}° ({pixel_pct:.2f}% px): "
        f"{_rgb_to_hex(p_rgb)} → target {_rgb_to_hex(g_rgb)} "
        f"(hue_err={hue_err:+.1f}°, sat_ratio={sat_ratio:.2f}x, luma_err={val_err:+.3f})."
    )
    return {
        "target_hue_deg": round(float(target_hue_deg % 360.0), 1),
        "pixel_pct": round(pixel_pct, 3),
        "verdict": verdict,
        "summary": summary,
        "skin_overlap_warning": skin_warning,
        "graded": {"hex": _rgb_to_hex(g_rgb), "rgb": [round(float(x), 4) for x in g_rgb], "hue_deg": round(g_hue, 1), "sat": round(g_sat, 3), "val": round(g_val, 3)},
        "current_lut": {"hex": _rgb_to_hex(p_rgb), "rgb": [round(float(x), 4) for x in p_rgb], "hue_deg": round(p_hue, 1), "sat": round(p_sat, 3), "val": round(p_val, 3)},
        "errors": {"hue_err_deg": round(hue_err, 2), "sat_ratio_needed": round(sat_ratio, 3), "val_err": round(val_err, 4), "rgb_mae": round(rgb_mae, 4)},
        "suggested_edit": None if matched else {
            "target_hue_deg": edit_center,
            "hue_width_deg": float(np.clip(hue_width_deg + 10.0, 35.0, 55.0)),
            "hue_shift_deg": sug_hue,
            "sat_scale": sug_sat,
            "luma_shift": sug_lum,
            "min_sat": 0.08,
        },
    }


def render_multi_row_contact_sheet(
    rows_spec: list[dict],
    curr_lut: CubeLUT,
    curr_label: str,
    out_image_path: str | Path,
    ref_lut: CubeLUT | None = None,
    ref_label: str = "Base",
    panel_width: int = 360,
) -> dict:
    """Render a multi-row labeled QA grid (Original | Ref | Current | Diff x6) across key frames."""
    if not rows_spec:
        raise ValueError("rows_spec must contain at least one frame entry")

    rendered_rows: list[np.ndarray] = []
    row_metrics: list[dict] = []

    for spec in rows_spec:
        graded = spec["graded"]
        log_fr = spec["log"]
        row_title = spec["title"]
        target_hue = spec.get("target_hue_deg")

        h, w = graded.shape[:2]
        tw = panel_width
        th = max(2, int(round(h * (tw / w))))
        g_small = cv2.resize(graded, (tw, th), interpolation=cv2.INTER_AREA)
        l_small = cv2.resize(log_fr, (tw, th), interpolation=cv2.INTER_AREA)
        curr_out = apply_lut_tetrahedral(curr_lut, l_small)

        orig_vis = g_small.copy()
        if target_hue is not None:
            hh, ss, _ = _rgb_to_hsv(g_small)
            m = (ss >= 0.12) & (_circular_dist_deg(hh, target_hue) <= 18.0)
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            tmp_bgr = np.round(np.clip(orig_vis[..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
            cv2.drawContours(tmp_bgr, contours, -1, (0, 255, 255), 1)
            orig_vis = tmp_bgr[..., ::-1].astype(np.float32) / 255.0

        panels = [_label_panel(orig_vis, row_title)]
        if ref_lut is not None:
            ref_out = apply_lut_tetrahedral(ref_lut, l_small)
            panels.append(_label_panel(ref_out, ref_label))
            panels.append(_label_panel(curr_out, curr_label))
            diff_mag = np.clip(np.mean(np.abs(curr_out - ref_out), axis=-1) * 6.0 * 255.0, 0.0, 255.0).astype(np.uint8)
            heat = cv2.applyColorMap(diff_mag, cv2.COLORMAP_INFERNO)[..., ::-1].astype(np.float32) / 255.0
            panels.append(_label_panel(heat, "Diff x6"))
            ref_acc = round((1.0 - float(np.mean(np.abs(ref_out - g_small)))) * 100.0, 2)
        else:
            panels.append(_label_panel(l_small, "Reconstructed Log"))
            panels.append(_label_panel(curr_out, curr_label))
            ref_acc = None

        curr_acc = round((1.0 - float(np.mean(np.abs(curr_out - g_small)))) * 100.0, 2)
        row_metrics.append({"title": row_title, "curr_acc_pct": curr_acc, "ref_acc_pct": ref_acc})

        sep_v = np.full((panels[0].shape[0], 3, 3), (38, 45, 56), dtype=np.uint8)
        row_img = panels[0]
        for p in panels[1:]:
            row_img = np.hstack([row_img, sep_v, p])
        rendered_rows.append(row_img)

    # Pad any mismatched row heights (if mixed aspect ratio clips) cleanly
    max_w = max(r.shape[1] for r in rendered_rows)
    padded_rows = []
    for r in rendered_rows:
        if r.shape[1] < max_w:
            pad = np.full((r.shape[0], max_w - r.shape[1], 3), (12, 15, 20), dtype=np.uint8)
            r = np.hstack([r, pad])
        padded_rows.append(r)

    sep_h = np.full((4, max_w, 3), (38, 45, 56), dtype=np.uint8)
    grid = padded_rows[0]
    for r in padded_rows[1:]:
        grid = np.vstack([grid, sep_h, r])

    out_p = Path(out_image_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_p), grid):
        raise RuntimeError(f"Failed to write contact sheet: {out_p}")

    return {
        "contact_sheet_path": str(out_p),
        "rows": row_metrics,
        "dimensions": f"{grid.shape[1]}x{grid.shape[0]}",
    }
