# RELUT

Give RELUT a graded video (or a few clips from the same shoot) and it works backwards to a `33×33×3` `.cube` LUT. No paired raw footage needed.

Most LUT-matching tools break down when a color barely shows up in the clip — say, a couple of trees in a city shot. The solver fills that part of the cube by guessing, and those greens come out off-hue or too loud compared to the rest of the grade. RELUT pairs a deterministic Log-inversion + tetrahedral LUT solver with an MCP server and an agent skill so an AI coding agent can find the rare colors, measure how far off they are, polish the cube, check the previews, and keep only the changes that actually help.

## Supported formats

- **Apple Log 2** (`apple_log_2`) — Apple Wide Gamut, iPhone 17 Pro
- **Apple Log** (`apple_log`) — BT.2020, iPhone 15 / 16 Pro
- **Rec.709** (`rec709`) — display-referred Rec.709 / sRGB creative look LUTs

Planned (stubs registered, not implemented yet): Sony S-Log3, ARRI LogC4, Canon Log 2, Panasonic V-Log.

## Quick start (with an AI agent)

1. Clone this repo: `git clone https://github.com/AndyMLAndAI/RELUT.git`
2. Open [`init_prompt.md`](init_prompt.md) and paste the prompt inside it into your agent (Antigravity, Claude Code, Cursor, Codex, etc.).
3. The agent runs `python scripts/setup_relut.py`, checks `ffmpeg`/`ffprobe`, hooks up the `relut` MCP server, and copies `skills/relut/` into your agent's skills folder.
4. Send your graded clip(s) and say which format they came from (`Apple Log 2`, `Apple Log`, or `Rec.709`).
5. You get back a polished `33×33×3` `.cube` file, the untouched base cube (`v0_base.cube`), a metrics report (`.report.json`), and a side-by-side contact sheet (`Original | Base | Current | Diff ×6`).

## Requirements

- Python `3.11+`
- `ffmpeg` and `ffprobe` on `PATH`
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`
- `mcp>=2.0` (installed automatically by `pip install -e .`)

No GPU is required. Everything runs on CPU.

## Manual install and usage

```bash
python scripts/setup_relut.py
```

If you want to skip parts of setup:

```bash
python scripts/setup_relut.py --no-install --no-mcp --no-skill
# Or point at a specific client config / skills folder:
python scripts/setup_relut.py --mcp-config ~/.cursor/mcp.json --skill-dir ~/.cursor/skills/relut
```

`setup_relut.py` merges into existing MCP JSON configs without wiping other servers, and leaves a `.bak` copy before modifying an existing file.

### CLI

```bash
relut trace graded.mp4 --profile apple_log_2 --out look.cube --frames 36 --width 640
relut serve --port 8000     # local web UI
relut mcp                   # stdio MCP server
relut setup                 # same as scripts/setup_relut.py
```

Full CLI and web API notes: [`docs/CLI_AND_WEB.md`](docs/CLI_AND_WEB.md).

## How it works (short version)

1. **Stage 1 (`src/relut/stage1/`)** takes graded Rec.709 frames and estimates the underlying Log image using a deterministic color-science pass (floor/ceiling envelope recovery, damped 3-zone color constancy, analytical inverse curve + highlight shoulder expansion). There's also an optional ~12K-param PyTorch residual module ("AI sprinkles"), though by default RELUT runs the deterministic engine unless a trained checkpoint beats it.
2. **Stage 2 (`src/relut/stage2/`)** fits a ridge-regularized polynomial prior over the cube and solves a sparse tetrahedral IRLS system (`33×33×3`) against the sampled pixels. Rare colors get inverse-sqrt bin weighting so sky and walls don't drown them out.
3. **Polish loop (`src/relut/session.py`, `src/relut/color/lut_polish.py`)** caches frames inside a session folder so every edit re-scores in under a second. The agent measures niche-hue errors directly, runs targeted hue edits and gentle family harmonization/smoothing, inspects a multi-row contact sheet, and keeps or reverts edits based on real numbers.

More detail in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## MCP tools

14 tools are exposed to the agent (`relut.mcp_server`, v0.2.0):

- **Session workflow:** `start_lut_session`, `extract_and_diagnose`, `measure_niche_color_error`, `apply_session_edit`, `auto_polish_lut`, `rollback_session`, `get_session_history`, `finalize_lut`
- **Visual checks:** `render_qa_sheet`, `view_preview_image` (returns an inline PNG for vision-capable clients)
- **Standalone utilities:** `list_supported_profiles`, `inspect_lut`, `diagnose_lut`, `extract_frame`

The server also ships workflow `instructions`, the `relut://profiles` resource, and the `relut_lut_extraction_prompt` prompt.

## What the numbers look like

On a local benchmark of 6 Apple Log 2 RAW clips × 10 `.cube` LUTs (deterministic Stage 1 → Stage 2, tested on held-out frames from unseen shots):

- Stage 1 Log reconstruction mean: `97.46%`
- Stage 2 LUT retracing mean on unseen RAW frames: `96.12%` (9 of 10 LUTs landed between `95.38%` and `97.60%`; the darkest moody look was `93.53%`)
- On compressed H.264 CRF-22 4:2:0 footage (held-out clips), Stage 2 stayed in `94.84%–98.05%`

Honest caveat: round-trip accuracy on a clip only tells you how well the LUT fits the colors that were *actually in that clip*. Unobserved colors are still extrapolated — which is the whole reason the cohesion check and polish loop exist.

## Running tests

```bash
python -m pytest -q tests/
```

Last run: `25 passed` (1 upstream `anyio` deprecation warning on pytest).

## Layout

```text
init_prompt.md                  # paste this into your agent on day one
docs/
  ARCHITECTURE.md               # math, stages, session cache, cohesion score
  CLI_AND_WEB.md                # CLI flags, web UI, FastAPI routes
  TROUBLESHOOTING.md            # common Windows/FFmpeg/MCP hiccups
scripts/
  setup_relut.py                # install + MCP config + skill copy
  run_benchmark.py              # RAW+LUT and YouTube benchmark runner
skills/relut/
  SKILL.md                      # agent playbook
  references/
    color_family_guide.md       # hue angles and color-family notes
    worked_example.md           # sample multi-clip session transcript
src/relut/
  color/                        # profiles, .cube I/O, edits, polish, diagnostics
  stage1/                       # deterministic Log inversion + optional AI module
  stage2/                       # prior + sparse tetrahedral IRLS solver
  video/                        # ffmpeg/ffprobe wrappers
  web/                          # FastAPI backend + static UI
  session.py                    # cached session workspace & keep/revert gate
  mcp_server.py                 # MCP server
  pipeline.py                   # single/multi-clip runner
  setup_helper.py               # setup logic
  cli.py                        # `relut` command
tests/                          # unit, oracle, API, MCP, session & regression tests
CONTRIBUTING.md
CHANGELOG.md
LICENSE
```

## License

MIT — see [`LICENSE`](LICENSE).
