"""Smooth, banding-free 3D .cube LUT editing utilities (hue-region, balance, saturation)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from relut.color.cube_io import CubeLUT, load_cube, save_cube


def _rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0, 1] -> (H in [0, 360), S in [0, 1], V in [0, 1])."""
    arr = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn

    hue = np.zeros_like(mx, dtype=np.float64)
    m_r = (diff > 1e-6) & (mx == r)
    m_g = (diff > 1e-6) & (mx == g)
    m_b = (diff > 1e-6) & (mx == b)
    hue[m_r] = (60.0 * ((g[m_r] - b[m_r]) / diff[m_r])) % 360.0
    hue[m_g] = (60.0 * ((b[m_g] - r[m_g]) / diff[m_g]) + 120.0) % 360.0
    hue[m_b] = (60.0 * ((r[m_b] - g[m_b]) / diff[m_b]) + 240.0) % 360.0
    hue_f32 = hue.astype(np.float32)
    hue_f32 = np.where(hue_f32 >= 360.0, 0.0, hue_f32)
    sat = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)
    return hue_f32, sat.astype(np.float32), mx.astype(np.float32)


def _hsv_to_rgb(hue: np.ndarray, sat: np.ndarray, val: np.ndarray) -> np.ndarray:
    """Vectorized (H in [0, 360), S in [0, 1], V in [0, 1]) -> RGB [0, 1]."""
    h = (np.asarray(hue, dtype=np.float64) % 360.0) / 60.0
    s = np.clip(np.asarray(sat, dtype=np.float64), 0.0, 1.0)
    v = np.clip(np.asarray(val, dtype=np.float64), 0.0, 1.0)
    i = np.floor(h).astype(np.int32) % 6
    f = h - np.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)


def edit_hue_region(
    cube_path: str | Path,
    out_cube_path: str | Path,
    target_hue_deg: float,
    hue_width_deg: float = 45.0,
    hue_shift_deg: float = 0.0,
    sat_scale: float = 1.0,
    luma_shift: float = 0.0,
    min_sat: float = 0.08,
) -> CubeLUT:
    """Smoothly adjust a target hue region (e.g. greens ~120 deg) in a .cube LUT."""
    if hue_width_deg <= 0.0:
        raise ValueError(f"hue_width_deg must be > 0, got {hue_width_deg}")
    if sat_scale < 0.0:
        raise ValueError(f"sat_scale must be >= 0, got {sat_scale}")
    if min_sat < 0.0 or min_sat >= 1.0:
        raise ValueError(f"min_sat must be in [0, 1), got {min_sat}")

    lut = load_cube(cube_path)
    table = lut.table.copy()
    hue, sat, val = _rgb_to_hsv(table)

    # Circular angular distance in degrees
    d_hue = np.abs(((hue - target_hue_deg + 180.0) % 360.0) - 180.0)
    sigma = max(hue_width_deg * 0.5, 1.0)
    w_hue = np.exp(-0.5 * np.square(d_hue / sigma))
    w_sat = np.clip((sat - min_sat) / max(min_sat, 0.05), 0.0, 1.0)
    mask = (w_hue * w_sat).astype(np.float32)

    new_hue = (hue + mask * hue_shift_deg) % 360.0
    new_sat = np.clip(sat * (1.0 + mask * (sat_scale - 1.0)), 0.0, 1.0)
    new_val = np.clip(val + mask * luma_shift, 0.0, 1.0)
    edited = _hsv_to_rgb(new_hue, new_sat, new_val)

    save_cube(
        out_cube_path,
        edited,
        title=lut.title,
        comments=lut.comments,
        domain_min=lut.domain_min,
        domain_max=lut.domain_max,
    )
    return CubeLUT(
        table=edited,
        title=lut.title,
        domain_min=lut.domain_min,
        domain_max=lut.domain_max,
        comments=lut.comments,
    )


def edit_color_balance(
    cube_path: str | Path,
    out_cube_path: str | Path,
    zone: str = "all",
    r_shift: float = 0.0,
    g_shift: float = 0.0,
    b_shift: float = 0.0,
    sat_scale: float = 1.0,
    contrast: float = 1.0,
) -> CubeLUT:
    """Adjust RGB balance, saturation, and contrast in shadows/midtones/highlights/all."""
    if sat_scale < 0.0:
        raise ValueError(f"sat_scale must be >= 0, got {sat_scale}")
    if contrast < 0.0:
        raise ValueError(f"contrast must be >= 0, got {contrast}")

    lut = load_cube(cube_path)
    table = lut.table.copy()
    luma = 0.2126 * table[..., 0] + 0.7152 * table[..., 1] + 0.0722 * table[..., 2]

    z = zone.lower().strip()
    if z == "shadows":
        w = np.square(np.clip(1.0 - luma / 0.5, 0.0, 1.0))[..., None]
    elif z == "highlights":
        w = np.square(np.clip((luma - 0.5) / 0.5, 0.0, 1.0))[..., None]
    elif z == "midtones":
        w = np.clip(1.0 - np.abs(luma - 0.5) * 2.0, 0.0, 1.0)[..., None]
    elif z == "all":
        w = np.ones_like(luma)[..., None]
    else:
        raise ValueError(f"Invalid zone '{zone}'. Expected one of: shadows, midtones, highlights, all")

    shift = np.array([r_shift, g_shift, b_shift], dtype=np.float32)
    table = np.clip(table + w * shift, 0.0, 1.0)

    if abs(contrast - 1.0) > 1e-4:
        table = np.clip((table - 0.5) * contrast + 0.5, 0.0, 1.0)
    if abs(sat_scale - 1.0) > 1e-4:
        l_new = (0.2126 * table[..., 0] + 0.7152 * table[..., 1] + 0.0722 * table[..., 2])[..., None]
        table = np.clip(l_new + sat_scale * (table - l_new), 0.0, 1.0)

    save_cube(
        out_cube_path,
        table,
        title=lut.title,
        comments=lut.comments,
        domain_min=lut.domain_min,
        domain_max=lut.domain_max,
    )
    return CubeLUT(
        table=table,
        title=lut.title,
        domain_min=lut.domain_min,
        domain_max=lut.domain_max,
        comments=lut.comments,
    )


def inspect_lut_summary(cube_path: str | Path) -> dict:
    """Return structural and hue-sector summary for a .cube LUT."""
    lut = load_cube(cube_path)
    t = lut.table
    hue, sat, _ = _rgb_to_hsv(t)
    sectors = {
        "reds": 0.0,
        "yellows": 60.0,
        "greens": 120.0,
        "cyans": 180.0,
        "blues": 240.0,
        "magentas": 300.0,
    }
    sector_stats = {}
    for name, center in sectors.items():
        d = np.abs(((hue - center + 180.0) % 360.0) - 180.0)
        m = (d < 30.0) & (sat > 0.15)
        if np.any(m):
            sector_stats[name] = {
                "mean_rgb": [round(float(x), 4) for x in t[m].mean(axis=0)],
                "mean_sat": round(float(sat[m].mean()), 4),
                "cell_pct": round(float(np.mean(m) * 100.0), 2),
            }
    return {
        "path": str(cube_path),
        "title": lut.title,
        "size": lut.size,
        "domain_min": list(lut.domain_min),
        "domain_max": list(lut.domain_max),
        "min_rgb": [round(float(x), 4) for x in t.min(axis=(0, 1, 2))],
        "max_rgb": [round(float(x), 4) for x in t.max(axis=(0, 1, 2))],
        "hue_sectors": sector_stats,
    }
