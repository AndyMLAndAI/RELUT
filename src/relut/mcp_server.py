"""RELUT MCP Server — agent-optimized, session-based 3D LUT extraction, polish, and visual QA."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Annotated, Literal
import cv2
import numpy as np
from pydantic import Field
from mcp.server.mcpserver import Image, MCPServer
from mcp.types import ToolAnnotations

from relut.color.cube_io import apply_lut_tetrahedral, load_cube
from relut.color.lut_edit import (
    _rgb_to_hsv,
    edit_color_balance,
    edit_hue_region,
    inspect_lut_summary,
)
from relut.color.lut_polish import (
    analyze_footage_hue_distribution,
    anchor_lut_neutral_axis,
    compare_luts,
    diagnose_lut_cohesion,
    find_frames_with_hue,
    harmonize_lut_family,
    render_comparison_sheet,
    smooth_lut_3d,
)
from relut.color.profiles import list_log_profiles
from relut.pipeline import DEFAULT_CKPT, RelutPipeline
from relut.session import RelutSession
from relut.video.io import sample_frames

SupportedProfile = Literal["apple_log_2", "apple_log", "rec709"]
EditKind = Literal["hue_region", "color_balance", "harmonize", "clean_neutrals", "smooth"]
BalanceZone = Literal["shadows", "midtones", "highlights", "all"]
PolishStrength = Literal["gentle", "balanced", "strong"]

_RO = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_RW = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)

_SERVER_INSTRUCTIONS = (
    "RELUT extracts, polishes, and harmonizes cohesive 33x33x3 .cube LUTs from graded footage "
    "(apple_log_2, apple_log, rec709). ALWAYS use the stateful session workflow first:\n"
    "1) start_lut_session(footage_paths, profile, look_name)\n"
    "2) extract_and_diagnose(session_id) -> creates v0_base, caches frames, hunts niche hues, returns next_actions\n"
    "3) For each sparse/niche hue: measure_niche_color_error(session_id, target_hue_deg) -> apply its suggested_edit "
    "via apply_session_edit(edit='hue_region', ...)\n"
    "4) auto_polish_lut(session_id, strength='balanced', protect_skin=True) -> auto keep/revert gate\n"
    "5) render_qa_sheet(session_id) then view_preview_image(path) if you have vision\n"
    "6) Iterate at most 4-5 times (respect KEEP/REVERT verdicts), then finalize_lut(session_id)."
)

mcp = MCPServer(
    "relut",
    title="RELUT — Cohesive 3D LUT Tracer",
    description="Session-based blind Log reconstruction, sparse-color recovery, family harmonization, and visual QA for 33x33x3 .cube LUTs.",
    instructions=_SERVER_INSTRUCTIONS,
    version="0.2.0",
)


# ---------------------------------------------------------------------------
# PRIMARY SESSION-BASED AGENT TOOLS (14 clean, zero-redundancy MCP tools)
# ---------------------------------------------------------------------------

@mcp.tool(title="List Supported Profiles", annotations=_RO)
def list_supported_profiles() -> dict:
    """List supported source formats (apple_log_2, apple_log, rec709) and planned profiles."""
    profiles = [asdict(p) for p in list_log_profiles()]
    return {
        "supported": [p for p in profiles if p["supported"]],
        "planned": [p for p in profiles if not p["supported"]],
    }


@mcp.tool(title="Start LUT Session", annotations=_RW)
def start_lut_session(
    footage_paths: Annotated[list[str], Field(description="Absolute or workspace paths to 1+ graded videos or images")],
    profile: Annotated[SupportedProfile, Field(description="Source format: apple_log_2 (iPhone 17 Pro), apple_log (BT.2020), or rec709")] = "apple_log_2",
    look_name: Annotated[str, Field(description="Clean human name for the final LUT (e.g. 'Tokyo Night')")] = "RELUT_Look",
    work_dir: Annotated[str | None, Field(description="Optional custom directory to store session files")] = None,
) -> dict:
    """Create a persistent, frame-cached LUT workspace for 1+ clips. Next step: call extract_and_diagnose(session_id)."""
    sess = RelutSession.create(
        footage_paths=footage_paths,
        profile=profile,
        look_name=look_name,
        work_dir=work_dir,
    )
    return {
        "session_id": sess.session_id,
        "session_dir": str(sess.dir),
        "profile": sess.meta["profile"],
        "clip_count": len(sess.meta["footage_paths"]),
        "next_action": {
            "tool": "extract_and_diagnose",
            "args": {"session_id": sess.session_id},
        },
    }


@mcp.tool(title="Extract Base LUT & Diagnose", annotations=_RW)
def extract_and_diagnose(
    session_id: Annotated[str, Field(description="Session ID returned by start_lut_session")],
    frames_per_clip: Annotated[int, Field(ge=1, le=64, description="Sampled frames per clip (16-24 balanced, 36-48 max)")] = 18,
    max_width: Annotated[int, Field(ge=64, le=1920, description="Working width in pixels (480 fast, 640-960 high quality)")] = 480,
    use_sprinkles: Annotated[bool, Field(description="Use Stage 1 AI residual sprinkles if a checkpoint exists")] = True,
    max_samples: Annotated[int, Field(ge=5000, le=300000, description="Stratified pixel samples for tetrahedral solver")] = 120_000,
    irls_iters: Annotated[int, Field(ge=1, le=8, description="IRLS robust refinement iterations")] = 4,
) -> dict:
    """One-shot Phase 1-3: audit footage hues, extract v0_base.cube, cache frames for instant scoring, diagnose cohesion, hunt niche frames, and return next_actions."""
    return RelutSession.load(session_id).extract_and_diagnose(
        frames_per_clip=frames_per_clip,
        max_width=max_width,
        use_sprinkles=use_sprinkles,
        max_samples=max_samples,
        irls_iters=irls_iters,
    )


@mcp.tool(title="Measure Niche Color Error", annotations=_RO)
def measure_niche_color_error(
    session_id: Annotated[str, Field(description="Session ID")],
    target_hue_deg: Annotated[float, Field(ge=0.0, lt=360.0, description="Target hue in degrees (0=red, 28=skin, 60=yellow, 120=green, 180=cyan, 210=sky, 240=blue, 300=magenta)")] = 120.0,
    hue_width_deg: Annotated[float, Field(ge=10.0, le=90.0, description="Hue sampling width in degrees")] = 35.0,
    version: Annotated[str | None, Field(description="Version ID (defaults to current_version; accepts 'best' or 'base')")] = None,
    footage_path: Annotated[str | None, Field(description="Optional specific clip path (auto-picks best frame if omitted)")] = None,
    frame_index: Annotated[int | None, Field(ge=0, description="Optional specific frame index")] = None,
) -> dict:
    """Measure exact HSV/RGB error on the clearest frame containing a niche color and return a safe suggested_edit to pass directly to apply_session_edit."""
    return RelutSession.load(session_id).measure_niche_color(
        target_hue_deg=target_hue_deg,
        hue_width_deg=hue_width_deg,
        version=version,
        footage_path=footage_path,
        frame_index=frame_index,
    )


@mcp.tool(title="Apply Versioned Session Edit", annotations=_RW)
def apply_session_edit(
    session_id: Annotated[str, Field(description="Session ID")],
    edit: Annotated[EditKind, Field(description="Edit type: hue_region, color_balance, harmonize, clean_neutrals, or smooth")],
    parent: Annotated[str | None, Field(description="Parent version ID (defaults to current_version)")] = None,
    label: Annotated[str | None, Field(description="Short tag for the version name (e.g. 'greens_fix')")] = None,
    auto_keep_gate: Annotated[bool, Field(description="Auto-reject edits that degrade accuracy/cohesion or add inversions")] = True,
    # hue_region params
    target_hue_deg: Annotated[float | None, Field(ge=0.0, lt=360.0, description="[hue_region] Target hue in degrees")] = None,
    hue_width_deg: Annotated[float, Field(ge=10.0, le=120.0, description="[hue_region] Smoothness width in degrees")] = 45.0,
    hue_shift_deg: Annotated[float, Field(ge=-45.0, le=45.0, description="[hue_region] Hue rotation in degrees")] = 0.0,
    sat_scale: Annotated[float, Field(ge=0.0, le=2.0, description="[hue_region/color_balance] Saturation multiplier (1.0=unchanged)")] = 1.0,
    luma_shift: Annotated[float, Field(ge=-0.25, le=0.25, description="[hue_region] Luminance shift")] = 0.0,
    min_sat: Annotated[float, Field(ge=0.0, lt=1.0, description="[hue_region] Minimum saturation mask threshold")] = 0.08,
    # color_balance params
    zone: Annotated[BalanceZone, Field(description="[color_balance] Target luminance zone")] = "all",
    r_shift: Annotated[float, Field(ge=-0.25, le=0.25, description="[color_balance] Red offset")] = 0.0,
    g_shift: Annotated[float, Field(ge=-0.25, le=0.25, description="[color_balance] Green offset")] = 0.0,
    b_shift: Annotated[float, Field(ge=-0.25, le=0.25, description="[color_balance] Blue offset")] = 0.0,
    contrast: Annotated[float, Field(ge=0.5, le=1.6, description="[color_balance] Contrast multiplier")] = 1.0,
    # harmonize / clean_neutrals / smooth params
    strength: Annotated[float, Field(ge=0.0, le=1.0, description="[harmonize/clean_neutrals] Effect strength")] = 0.55,
    protect_skin: Annotated[bool, Field(description="[harmonize] Protect skin tones (~15-45 deg)")] = True,
    smooth_strength: Annotated[float, Field(ge=0.0, le=1.0, description="[harmonize] Residual delta smoothing")] = 0.25,
    anchor_sectors: Annotated[list[str] | None, Field(description="[harmonize] Optional strong hue sectors defining the family")] = None,
    shadows_preserve: Annotated[float, Field(ge=0.0, le=1.0, description="[clean_neutrals] Preserve intentional shadow tint")] = 0.6,
    highlights_preserve: Annotated[float, Field(ge=0.0, le=1.0, description="[clean_neutrals] Preserve intentional highlight tint")] = 0.6,
    sigma: Annotated[float, Field(ge=0.1, le=2.0, description="[smooth] Gaussian sigma")] = 0.6,
    blend: Annotated[float, Field(ge=0.0, le=1.0, description="[smooth] Blend between original and smoothed")] = 0.45,
    preserve_endpoints: Annotated[bool, Field(description="[smooth] Keep exact black/white LUT corners")] = True,
) -> dict:
    """Apply an immutable versioned edit, score instantaneously on cached frames, and enforce the KEEP/REVERT gate."""
    if edit == "hue_region":
        if target_hue_deg is None:
            raise ValueError("target_hue_deg is required when edit='hue_region'.")
        params = {
            "target_hue_deg": target_hue_deg,
            "hue_width_deg": hue_width_deg,
            "hue_shift_deg": hue_shift_deg,
            "sat_scale": sat_scale,
            "luma_shift": luma_shift,
            "min_sat": min_sat,
        }
    elif edit == "color_balance":
        params = {
            "zone": zone,
            "r_shift": r_shift,
            "g_shift": g_shift,
            "b_shift": b_shift,
            "sat_scale": sat_scale,
            "contrast": contrast,
        }
    elif edit == "harmonize":
        params = {
            "strength": strength,
            "protect_skin": protect_skin,
            "smooth_strength": smooth_strength,
            "anchor_sectors": anchor_sectors,
        }
    elif edit == "clean_neutrals":
        params = {
            "strength": strength,
            "shadows_preserve": shadows_preserve,
            "highlights_preserve": highlights_preserve,
        }
    else:
        params = {
            "sigma": sigma,
            "blend": blend,
            "preserve_endpoints": preserve_endpoints,
        }
    return RelutSession.load(session_id).apply_edit(
        edit=edit,
        params=params,
        parent=parent,
        label=label,
        auto_keep_gate=auto_keep_gate,
    )


@mcp.tool(title="Auto-Polish LUT Pass", annotations=_RW)
def auto_polish_lut(
    session_id: Annotated[str, Field(description="Session ID")],
    strength: Annotated[PolishStrength, Field(description="Polish intensity: gentle, balanced, or strong")] = "balanced",
    protect_skin: Annotated[bool, Field(description="Protect skin tones (~15-45 deg) during harmonization")] = True,
) -> dict:
    """Smart conditional polish (harmonize -> clean neutrals -> smooth) with automatic 0.5x retry fallback and KEEP/REVERT gate."""
    return RelutSession.load(session_id).auto_polish(strength=strength, protect_skin=protect_skin)


@mcp.tool(title="Rollback Session Version", annotations=_RW)
def rollback_session(
    session_id: Annotated[str, Field(description="Session ID")],
    version: Annotated[str | None, Field(description="Version ID to restore ('best', 'base', or e.g. 'v1_greens_fix')")] = "best",
) -> dict:
    """Reset the session's current_version to 'best' (default), 'base', or a specific version ID."""
    return RelutSession.load(session_id).rollback(version=version)


@mcp.tool(title="Get Session History", annotations=_RO)
def get_session_history(
    session_id: Annotated[str, Field(description="Session ID")],
) -> dict:
    """Return a compact table of every kept and reverted iteration in the session."""
    return RelutSession.load(session_id).history()


@mcp.tool(title="Render Multi-Row QA Sheet", annotations=_RW)
def render_qa_sheet(
    session_id: Annotated[str, Field(description="Session ID")],
    version: Annotated[str | None, Field(description="Version ID to render (defaults to current_version)")] = None,
    compare_to: Annotated[str, Field(description="Reference version ('base', 'best', or version ID)")] = "base",
    panel_width: Annotated[int, Field(ge=160, le=720, description="Pixel width per panel")] = 360,
    max_rows: Annotated[int, Field(ge=1, le=4, description="Max key rows (hero, niche hue, skin, secondary clip)")] = 4,
) -> dict:
    """Render one labeled multi-row PNG grid (Original | Ref | Current | Diff x6) across key footage frames. Call view_preview_image on the returned path if you support vision."""
    return RelutSession.load(session_id).render_qa_sheet(
        version=version,
        compare_to=compare_to,
        panel_width=panel_width,
        max_rows=max_rows,
    )


@mcp.tool(title="View Preview Image (Vision)", annotations=_RO)
def view_preview_image(
    image_path: Annotated[str, Field(description="Path to a generated PNG preview or QA contact sheet")],
) -> Image:
    """Return a PNG preview inline as an MCP image so vision-capable AI agents can inspect color accuracy directly."""
    p = Path(image_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Preview image not found: {image_path}")
    if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError(f"Unsupported image extension: {p.suffix}")
    fmt = "jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else p.suffix.lstrip(".").lower()
    return Image(path=str(p), format=fmt)


@mcp.tool(title="Finalize & Export LUT", annotations=_RW)
def finalize_lut(
    session_id: Annotated[str, Field(description="Session ID")],
    out_path: Annotated[str | None, Field(description="Optional output .cube path (defaults to session dir)")] = None,
    version: Annotated[str | None, Field(description="Version to export (defaults to 'best')")] = "best",
    title: Annotated[str | None, Field(description="Optional TITLE written inside the .cube header")] = None,
) -> dict:
    """Export the winning .cube LUT with clean metadata, write .report.json, render final QA contact sheet, and return the before->after delivery packet."""
    return RelutSession.load(session_id).finalize(out_path=out_path, version=version, title=title)


# ---------------------------------------------------------------------------
# DIRECT / STANDALONE .CUBE UTILITIES (kept crisp for ad-hoc checks)
# ---------------------------------------------------------------------------

@mcp.tool(title="Inspect Standalone .cube LUT", annotations=_RO)
def inspect_lut(cube_path: Annotated[str, Field(description="Path to a .cube 3D LUT file")]) -> dict:
    """Inspect a standalone .cube LUT's size, title, domain, RGB bounds, and 6-sector hue summary."""
    return inspect_lut_summary(cube_path)


@mcp.tool(title="Diagnose Standalone .cube LUT", annotations=_RO)
def diagnose_lut(
    cube_path: Annotated[str, Field(description="Path to a .cube 3D LUT file")],
    footage_paths: Annotated[list[str] | None, Field(description="Optional source clips to cross-check hue coverage")] = None,
    num_frames_per_clip: Annotated[int, Field(ge=1, le=48, description="Frames sampled per clip if footage_paths given")] = 16,
) -> dict:
    """Run a full cohesion, smoothness, inversion, neutral-drift, and outlier-sector diagnostic on any .cube LUT."""
    return diagnose_lut_cohesion(
        cube_path=cube_path,
        footage_paths=footage_paths,
        num_frames_per_clip=num_frames_per_clip,
    )


@mcp.tool(title="Extract Video Frame PNG", annotations=_RW)
def extract_frame(
    media_path: Annotated[str, Field(description="Path to video or image")],
    out_image_path: Annotated[str, Field(description="Destination PNG path")],
    frame_index: Annotated[int, Field(ge=0, description="0-based frame index")] = 0,
    max_width: Annotated[int, Field(ge=64, le=1920, description="Max output width")] = 960,
) -> dict:
    """Extract a single frame from a video as PNG for ad-hoc inspection."""
    frames, _, info = sample_frames(
        media_path,
        num_frames=1,
        max_width=max_width,
        bit_depth=8,
        frame_indices=[frame_index],
    )
    out_p = Path(out_image_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bgr = np.round(np.clip(frames[0, ..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(out_p), bgr):
        raise RuntimeError(f"Failed to write extracted frame: {out_p}")
    return {"image_path": str(out_p), "resolution": f"{info.width}x{info.height}"}


# ---------------------------------------------------------------------------
# PYTHON-IMPORTABLE DIRECT HELPERS (backward-compatible with scripts & tests)
# ---------------------------------------------------------------------------

def trace_lut(
    graded_path: str,
    out_cube_path: str,
    profile: str = "apple_log_2",
    num_frames: int = 24,
    max_width: int = 480,
    use_sprinkles: bool = True,
) -> dict:
    """Trace a 33x33x3 .cube LUT from a single graded video or image."""
    pipe = RelutPipeline(
        profile_name=profile,
        checkpoint_path=DEFAULT_CKPT if use_sprinkles else None,
        use_sprinkles=use_sprinkles,
    )
    res = pipe.trace_video(graded_path, out_cube_path, num_frames=num_frames, max_width=max_width)
    summary = res.summary_dict()
    summary["mode"] = "algo_plus_ai" if pipe.reconstructor.sprinkles is not None else "algo_only"
    return summary


def trace_lut_batch(
    graded_paths: list[str],
    out_cube_path: str,
    profile: str = "apple_log_2",
    frames_per_clip: int = 16,
    max_width: int = 480,
    use_sprinkles: bool = True,
    title: str = "RELUT Unified LUT",
) -> dict:
    """Extract ONE unified 33x33x3 .cube LUT pooled across multiple graded videos/images."""
    pipe = RelutPipeline(
        profile_name=profile,
        checkpoint_path=DEFAULT_CKPT if use_sprinkles else None,
        use_sprinkles=use_sprinkles,
    )
    res = pipe.trace_multiple(
        graded_paths=graded_paths,
        out_cube_path=out_cube_path,
        frames_per_clip=frames_per_clip,
        max_width=max_width,
        title=title,
    )
    summary = res.summary_dict()
    summary["clips_pooled"] = len(graded_paths)
    summary["mode"] = "algo_plus_ai" if pipe.reconstructor.sprinkles is not None else "algo_only"
    return summary


def analyze_footage_colors(footage_paths: list[str], num_frames_per_clip: int = 24, max_width: int = 320) -> dict:
    return analyze_footage_hue_distribution(footage_paths, num_frames_per_clip=num_frames_per_clip, max_width=max_width)


def find_niche_color_frames(
    footage_path: str,
    target_hue_deg: float = 120.0,
    hue_width_deg: float = 30.0,
    min_sat: float = 0.12,
    max_scan_frames: int = 36,
    top_k: int = 5,
) -> dict:
    return find_frames_with_hue(
        footage_path=footage_path,
        target_hue_deg=target_hue_deg,
        hue_width_deg=hue_width_deg,
        min_sat=min_sat,
        max_scan_frames=max_scan_frames,
        top_k=top_k,
    )


def edit_lut_hue_region(
    cube_path: str,
    out_cube_path: str,
    target_hue_deg: float = 120.0,
    hue_width_deg: float = 45.0,
    hue_shift_deg: float = 0.0,
    sat_scale: float = 1.0,
    luma_shift: float = 0.0,
    min_sat: float = 0.08,
) -> dict:
    edit_hue_region(
        cube_path=cube_path,
        out_cube_path=out_cube_path,
        target_hue_deg=target_hue_deg,
        hue_width_deg=hue_width_deg,
        hue_shift_deg=hue_shift_deg,
        sat_scale=sat_scale,
        luma_shift=luma_shift,
        min_sat=min_sat,
    )
    return inspect_lut_summary(out_cube_path)


def edit_lut_color_balance(
    cube_path: str,
    out_cube_path: str,
    zone: str = "all",
    r_shift: float = 0.0,
    g_shift: float = 0.0,
    b_shift: float = 0.0,
    sat_scale: float = 1.0,
    contrast: float = 1.0,
) -> dict:
    edit_color_balance(
        cube_path=cube_path,
        out_cube_path=out_cube_path,
        zone=zone,
        r_shift=r_shift,
        g_shift=g_shift,
        b_shift=b_shift,
        sat_scale=sat_scale,
        contrast=contrast,
    )
    return inspect_lut_summary(out_cube_path)


def harmonize_lut(
    cube_path: str,
    out_cube_path: str,
    strength: float = 0.6,
    protect_skin: bool = True,
    smooth_strength: float = 0.2,
    anchor_sectors: list[str] | None = None,
) -> dict:
    harmonize_lut_family(
        cube_path=cube_path,
        out_cube_path=out_cube_path,
        strength=strength,
        protect_skin=protect_skin,
        smooth_strength=smooth_strength,
        anchor_sectors=anchor_sectors,
    )
    return diagnose_lut_cohesion(out_cube_path)


def smooth_lut(
    cube_path: str,
    out_cube_path: str,
    sigma: float = 0.6,
    blend: float = 0.5,
    preserve_endpoints: bool = True,
) -> dict:
    smooth_lut_3d(
        cube_path=cube_path,
        out_cube_path=out_cube_path,
        sigma=sigma,
        blend=blend,
        preserve_endpoints=preserve_endpoints,
    )
    return diagnose_lut_cohesion(out_cube_path)


def clean_lut_neutrals(
    cube_path: str,
    out_cube_path: str,
    strength: float = 0.5,
    shadows_preserve: float = 0.5,
    highlights_preserve: float = 0.5,
) -> dict:
    anchor_lut_neutral_axis(
        cube_path=cube_path,
        out_cube_path=out_cube_path,
        strength=strength,
        shadows_preserve=shadows_preserve,
        highlights_preserve=highlights_preserve,
    )
    return diagnose_lut_cohesion(out_cube_path)


def compare_lut_iterations(cube_a_path: str, cube_b_path: str) -> dict:
    return compare_luts(cube_a_path, cube_b_path)


def evaluate_lut_iteration(
    cube_path: str,
    footage_paths: list[str],
    profile: str = "apple_log_2",
    num_frames_per_clip: int = 12,
    max_width: int = 480,
) -> dict:
    pipe = RelutPipeline(profile_name=profile, checkpoint_path=DEFAULT_CKPT, use_sprinkles=True)
    return pipe.evaluate_lut_on_footage(
        cube_path=cube_path,
        footage_paths=footage_paths,
        num_frames_per_clip=num_frames_per_clip,
        max_width=max_width,
    )


def preview_lut_on_footage(
    cube_path: str,
    footage_path: str,
    out_image_path: str,
    frame_index: int = 0,
    max_width: int = 960,
    target_hue_deg: float = 120.0,
) -> dict:
    if frame_index < 0:
        raise ValueError(f"frame_index must be >= 0, got {frame_index}")
    if max_width < 2:
        raise ValueError(f"max_width must be >= 2, got {max_width}")
    lut = load_cube(cube_path)
    frames, _, info = sample_frames(
        footage_path,
        num_frames=1,
        max_width=max_width,
        bit_depth=16,
        frame_indices=[frame_index],
    )
    graded = apply_lut_tetrahedral(lut, frames[0])

    out_p = Path(out_image_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bgr = np.round(np.clip(graded[..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(out_p), bgr):
        raise RuntimeError(f"Failed to write preview image: {out_p}")

    hue, sat, _ = _rgb_to_hsv(graded)
    green_mask = (np.abs(((hue - 120.0 + 180.0) % 360.0) - 180.0) < 35.0) & (sat > 0.12)
    target_mask = (np.abs(((hue - target_hue_deg + 180.0) % 360.0) - 180.0) < 25.0) & (sat > 0.12)
    return {
        "preview_image": str(out_p),
        "source_resolution": f"{info.width}x{info.height}",
        "green_pixel_pct": round(float(np.mean(green_mask) * 100.0), 2),
        "green_mean_rgb": [round(float(x), 4) for x in graded[green_mask].mean(axis=0)] if np.any(green_mask) else None,
        "target_hue_deg": float(target_hue_deg % 360.0),
        "target_pixel_pct": round(float(np.mean(target_mask) * 100.0), 2),
        "target_mean_rgb": [round(float(x), 4) for x in graded[target_mask].mean(axis=0)] if np.any(target_mask) else None,
    }


def render_lut_comparison(
    graded_path: str,
    cube_path: str,
    out_image_path: str,
    frame_index: int = 0,
    profile: str = "apple_log_2",
    prev_cube_path: str | None = None,
    target_hue_deg: float | None = None,
    hue_width_deg: float = 35.0,
    max_width: int = 640,
) -> dict:
    return render_comparison_sheet(
        graded_path=graded_path,
        cube_path=cube_path,
        out_image_path=out_image_path,
        frame_index=frame_index,
        profile_name=profile,
        prev_cube_path=prev_cube_path,
        target_hue_deg=target_hue_deg,
        hue_width_deg=hue_width_deg,
        max_width=max_width,
    )


# ---------------------------------------------------------------------------
# MCP RESOURCES & PROMPTS
# ---------------------------------------------------------------------------

@mcp.resource("relut://profiles")
def resource_profiles() -> str:
    """JSON list of supported and planned camera/display profiles."""
    return json.dumps([asdict(p) for p in list_log_profiles()], indent=2)


@mcp.prompt()
def relut_lut_extraction_prompt(
    profile: SupportedProfile = "apple_log_2",
    look_name: str = "Custom_Look",
) -> str:
    """Guided session-first prompt template for extracting, polishing, and harmonizing a cohesive .cube LUT."""
    return (
        f"Use the RELUT MCP session workflow for look '{look_name}' (profile='{profile}'): "
        "1) start_lut_session, 2) extract_and_diagnose, "
        "3) for each sparse/niche hue call measure_niche_color_error and apply its suggested_edit via apply_session_edit(edit='hue_region'), "
        "4) auto_polish_lut(strength='balanced', protect_skin=True), "
        "5) render_qa_sheet and view_preview_image, "
        "6) iterate only if score & visuals improve (respect KEEP/REVERT verdicts), then finalize_lut."
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
