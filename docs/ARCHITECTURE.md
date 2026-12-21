# Architecture

RELUT solves a blind inverse problem: given only a final graded Rec.709 video, recover a `33×33×3` `.cube` LUT that reproduces the grade and behaves smoothly on colors that barely appeared in the video.

```text
Graded Rec.709 clip(s)
   │
   ▼
Stage 1: Blind Log reconstruction (per clip)
   │  - floor/ceiling envelope recovery
   │  - damped 3-zone color constancy (off for monochrome)
   │  - analytical inverse Log profile + C1 highlight shoulder expansion
   │  - (optional) ~12K-param PyTorch residual module
   ▼
Stage 2: Sparse tetrahedral IRLS solver (pooled across all clips)
   │  - 16-term ridge-regularized forward prior (fills unobserved corners)
   │  - inverse-sqrt 3D bin balancing (protects rare colors)
   │  - Sobel edge downweighting (rejects 4:2:0 chroma bleeding)
   │  - 1st + 2nd order 3D Laplacian smoothing + Huber IRLS via Jacobi-PCG
   ▼
v0_base.cube
   │
   ▼
Session polish loop (cached frames in cache.npz)
   - niche-hue measurement (HSV error -> damped suggested_edit)
   - C1 soft-threshold family harmonization (protects skin ~15–45° & neutrals)
   - optional neutral-axis anchoring and 3D Gaussian smoothing
   - KEEP / REVERT gate on every edit
   - multi-row QA contact sheet (Original | Base | Current | Diff x6)
```

## Stage 1 (`src/relut/stage1/`)

- **`algorithm.py`** — the main deterministic engine (`AlgorithmicDegrader`). It estimates conservative scalar black-floor lift and highlight-ceiling compression, removes heavily damped shadow/midtone/highlight casts, optionally applies tone damping, and maps canonical Rec.709 back to the selected profile (`apple_log_2`, `apple_log`, or `rec709`).
- **`sprinkles.py`** — optional lightweight residual network (`~12K` params) with zero-initialized heads so an untrained module preserves the deterministic output identically. The pipeline runs algorithm-only if no checkpoint exists at `checkpoints/apple_log_2_sprinkles.pt`.
- **`dataset.py`, `train.py`** — precomputes episodes from `RAW/*.mov` + `LUTs/*.cube` (or procedural LUTs from `synthetic_luts.py`) with optional 4:2:0 + JPEG degradation. Training only marks `beats_algo: true` when validation accuracy on unseen LUTs matches or beats the deterministic baseline.

## Stage 2 (`src/relut/stage2/`)

- **`prior.py`** — fits a weighted 16-term polynomial basis in canonical Rec.709 + Log space over observed pixels and evaluates it on the full `N³` lattice. That prior anchors unobserved corners of the cube so extrapolation doesn't explode.
- **`solver.py`** — builds the exact 4-corner tetrahedral barycentric incidence matrix matching DaVinci Resolve and FFmpeg `lut3d=interp=tetrahedral`. Solves a regularized least-squares system with Huber IRLS (`irls_iters=4` default) using conjugate gradient with a Jacobi diagonal preconditioner.

Note on cube layout: tables are stored in `[B, G, R]` order with shape `(N, N, N, 3)`, matching the `.cube` specification where red varies fastest.

## Profiles (`src/relut/color/profiles.py`)

- `apple_log_2`: Apple Log transfer curve + Apple Wide Gamut primaries.
- `apple_log`: Apple Log transfer curve + ITU-R BT.2020 primaries.
- `rec709`: identity canonical transform for extracting Rec.709 → Rec.709 creative look LUTs.

Aliases (`"Apple Log"`, `"apple-log-2"`, `"Rec.709"`, `"bt709"`, `"srgb"`, etc.) are resolved inside `get_log_profile()`.

## Session cache and scoring (`src/relut/session.py`)

Every session folder (`runs/sessions/<slug>_<id>/`) stores:
- `session.json` — metadata, footage list, hue coverage, niche frame map, version DAG, `current_version`, `best_version`.
- `cache.npz` — per-clip `(graded_frames, reconstructed_log_frames)` float32 arrays computed once.
- `versions/*.cube` — immutable iteration snapshots (`v0_base.cube` is never overwritten).
- `previews/*.png` — multi-row QA contact sheets.

Composite score used by the `KEEP`/`REVERT` gate:

```text
composite_score = 0.60 * roundtrip_acc_pct + 0.40 * cohesion_score
```

`cohesion_score` (0–100) starts at 100 and subtracts penalties for 2nd-order Laplacian roughness (`laplacian_p99` and `laplacian_mean`), neutral-axis tone inversions, midtone neutral chroma drift, outlier hue sectors, and excessive clipping.

An edit is automatically reverted if:
- it introduces any new neutral-axis tone inversion, or
- round-trip accuracy drops more than `0.60%` vs its parent, or
- composite score regresses (unless it removes inversions or improves cohesion by `≥ 2.0` while keeping accuracy within `-0.45%`).

## Video I/O (`src/relut/video/io.py`)

Uses `ffprobe` and `ffmpeg` directly over rawvideo pipes (`rgb48le` for 16-bit sampling, `rgb24` for fast previews). On Windows, filter paths passed to `lut3d=file=...` go through two-level escaping (`_escape_ffmpeg_filter_path`) so spaces, colons, apostrophes, brackets, commas, and `=` don't break the filtergraph.
