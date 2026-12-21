# Changelog

## 0.2.0 — 2026-12-21

- Added `apple_log` (BT.2020) and `rec709` (display-referred look LUT) profiles with aliases in `get_log_profile()`.
- Added persistent, frame-cached LUT sessions (`src/relut/session.py`) with immutable `.cube` versioning, `cache.npz` scoring cache, automatic `KEEP`/`REVERT` gate, rollback, and final report export.
- Added `src/relut/color/lut_polish.py`: 12-sector footage hue audit, niche-color frame finder, `diagnose_lut_cohesion`, exact HSV niche-hue measurement with damped `suggested_edit`, C1 soft-threshold family harmonization, 3D Gaussian smoothing with endpoint preservation, neutral-axis anchoring, iteration diffs, single-frame comparison sheets, and multi-row QA contact sheets.
- Streamlined MCP server to 14 session-first tools with `instructions`, `Literal` enums, bounded Pydantic `Field` metadata, `ToolAnnotations`, and inline PNG returns via `view_preview_image`.
- Added automated setup (`scripts/setup_relut.py`, `src/relut/setup_helper.py`, `relut setup`), `skills/relut/`, `init_prompt.md`, and docs (`docs/ARCHITECTURE.md`, `docs/CLI_AND_WEB.md`, `docs/TROUBLESHOOTING.md`, `CONTRIBUTING.md`, `LICENSE`).
- Full bug audit across color I/O, LUT editing, profiles, synthetic LUTs, metrics, Stage 1/2, FFmpeg escaping, pipeline, MCP, CLI, FastAPI security/image exports, and web UI (`25 passed`).

## 0.1.0

- Initial RELUT release: Apple Log 2 profile, deterministic Stage 1 Log reconstructor + optional AI sprinkles module, Stage 2 sparse tetrahedral IRLS solver, CLI, FastAPI studio UI, benchmark runner, and first MCP server.
