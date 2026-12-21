<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/logo-lockup-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/brand/logo-lockup-light.svg" />
  <img src="docs/assets/brand/logo-lockup-dark.svg" alt="RELUT — Blind Log Reconstruction & 33x33x3 .cube Tracer" width="100%" />
</picture>

<p><strong>Give it a graded video and nothing else. Get a real <code>33&times;33&times;3 .cube</code> LUT back.</strong></p>

<p>
  <a href="https://tryrelut.pages.dev/"><img src="https://img.shields.io/badge/website-tryrelut.pages.dev-FF1FCB?style=flat-square&labelColor=0A0A0A" alt="Website tryrelut.pages.dev" /></a>
  <img src="https://img.shields.io/badge/version-v0.2.0-FAFAFA?style=flat-square&labelColor=0A0A0A" alt="Version v0.2.0" />
  <img src="https://img.shields.io/badge/license-MIT-00A63C?style=flat-square&labelColor=0A0A0A" alt="MIT License" />
  <img src="https://img.shields.io/badge/python-3.11%2B-1592FF?style=flat-square&labelColor=0A0A0A" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/MCP-14_tools-FF4B12?style=flat-square&labelColor=0A0A0A" alt="14 MCP Tools" />
  <img src="https://img.shields.io/badge/output-33x33x3_.cube-FAFAFA?style=flat-square&labelColor=0A0A0A" alt="33x33x3 .cube" />
  <img src="https://img.shields.io/badge/tests-25_passed-00A63C?style=flat-square&labelColor=0A0A0A" alt="25 Tests Passed" />
  <img src="https://img.shields.io/badge/runtime-local_CPU-A9ACB4?style=flat-square&labelColor=0A0A0A" alt="Local CPU" />
</p>

<p>
  <a href="https://tryrelut.pages.dev/"><strong>Website</strong></a> &nbsp;&bull;&nbsp;
  <a href="#start-in-60-seconds">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#proof-from-a-real-4k-run">Real 4K Proof</a> &nbsp;&bull;&nbsp;
  <a href="#how-it-actually-works">How It Works</a> &nbsp;&bull;&nbsp;
  <a href="docs/assets/SF_Golden_Test.cube">Sample .cube</a> &nbsp;&bull;&nbsp;
  <a href="init_prompt.md">init_prompt.md</a>
</p>

<br />

<img src="docs/assets/qa_sheet.jpg" alt="San Francisco QA contact sheet comparing original graded frame, v0 base LUT, v5 polished LUT, and 6x difference map" width="100%" />

<sub>Real 4K San Francisco run &mdash; <code>Original | Base | Polished v5 | Diff &times;6</code>. No paired raw clip. No GPU.</sub>

</div>

<br />

## The one annoying problem this solves

Every film-look LUT matcher falls apart on the exact same shot: a warm street scene with **one lonely tree**.

Because green barely shows up in the footage, normal solvers have almost no pixels to learn from. They guess wild values in the green corner of the `33×33×3` cube. The street looks great, the sky looks fine — and the second you drop that LUT onto a park clip, every leaf turns neon radioactive lime.

**RELUT** fixes that by pairing two things that cover each other's blind spots:

1. **Math does the heavy lifting** — reconstructs the Log signal behind your graded export and solves a regularized tetrahedral `.cube` in Resolve/FFmpeg `[B, G, R]` order.
2. **Your AI agent finishes the look** — uses 14 MCP tools to hunt down the clearest frame with rare greens or reds, measure the exact HSV error, make a gentle edit, check the visual sheet, and **throw away anything that makes the grade worse**.

> Built for editors, colorists, and tinkerers who just want a clean `.cube` — not a subscription, not a cloud upload, not a mystery box.

---

## Proof from a real 4K run

<table>
  <tr>
    <td align="center" width="25%">
      <img src="docs/assets/card_greens.jpg" alt="Alamo Square Greens" /><br />
      <strong>Alamo Greens</strong><br />
      <sub>Sparse foliage &middot; <code>98.58%</code></sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/assets/card_palace.jpg" alt="Palace of Fine Arts" /><br />
      <strong>Palace Warmth</strong><br />
      <sub>Skin protected &middot; <code>99.38%</code></sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/assets/card_hero.jpg" alt="San Francisco Street" /><br />
      <strong>Golden Street</strong><br />
      <sub>Neutral grays &middot; <code>98.99%</code></sub>
    </td>
    <td align="center" width="25%">
      <img src="docs/assets/card_rotunda.jpg" alt="Rotunda Shadows" /><br />
      <strong>Rotunda Shade</strong><br />
      <sub>Clip <code>24.8% &rarr; 8.2%</code></sub>
    </td>
  </tr>
</table>

What actually happened when the agent polished `SF_Golden_Test.cube` — including **every bad edit the safety gate rejected**:

| Version | What changed | Accuracy &middot; Cohesion | Gate |
| :--- | :--- | :---: | :---: |
| `v0_base` | Solved base cube from 20 frames (640px) | `99.75%` &middot; `60.8` | `BASE` |
| `v1_reds_fix` | Touched near skin band; cohesion dropped `-4.92` | `99.62%` &middot; `55.9` | `REVERTED` |
| `v2_greens_fix` | Composite regressed `-0.13` vs base greens | `99.75%` &middot; `60.5` | `REVERTED` |
| `v3_blues_fix` | Accuracy fell `-0.89%` (past `-0.60%` limit) | `98.86%` &middot; `59.2` | `REVERTED` |
| `v4_auto_1.0x` | Accuracy fell `-1.23%`; triggered `0.5×` retry | `98.52%` &middot; `77.9` | `REVERTED` |
| **`v5_auto_0.5x`** | Shadow clip `24.8% → 8.2%`, composite `+3.39` | **`99.18%` &middot; `70.1`** | **`KEPT`** |

> Want to drop the real output straight into Resolve, Premiere, Final Cut, CapCut, or FFmpeg? Grab [`SF_Golden_Test.cube`](docs/assets/SF_Golden_Test.cube) (`970 KB`).

### Held-out benchmark (no cherry-picking)

Across **6 Apple Log 2 RAW clips × 10 `.cube` LUTs** tested on unseen frames from held-out shots:

| Metric | Score | Honest note |
| :--- | :---: | :--- |
| **Stage 1** — Log reconstruction | **`97.46%`** | Deterministic color-science pass |
| **Stage 2** — Unseen RAW retrace | **`96.12%`** | 9 of 10 LUTs hit `95.38–97.60%`; darkest moody look was `93.53%` |
| **Compressed H.264** (CRF-22, 4:2:0) | **`94.84–98.05%`** | Held-out clips |

Round-trip accuracy only measures colors that *showed up* in the shot. Unobserved corners still get extrapolated — which is exactly why the cohesion check and polish loop exist.

---

## Supported camera formats

| Format | Profile flag | Color space | Status |
| :--- | :--- | :--- | :---: |
| **Apple Log 2** | `apple_log_2` | Apple Wide Gamut (iPhone 17 Pro) | Supported |
| **Apple Log** | `apple_log` | ITU-R BT.2020 (iPhone 15 / 16 Pro) | Supported |
| **Rec.709 Look** | `rec709` | Display-referred Rec.709 → Rec.709 | Supported |
| Sony S-Log3 · ARRI LogC4 · Canon Log 2 · V-Log | — | Stubs registered | Planned |

> Note on **Rec.709 mode**: it builds a creative look `.cube` meant to drop directly onto normal Rec.709 footage — not camera Log.

---

## Start in 60 seconds

**Requirements:** Python `3.11+` and `ffmpeg` / `ffprobe` on `PATH` (no GPU needed).

```bash
# 1. Clone the repo
git clone https://github.com/AndyMLAndAI/RELUT.git
cd RELUT

# 2. Install RELUT, wire up the MCP server, and copy the agent skill
python scripts/setup_relut.py
```

Using an AI coding agent (**Antigravity**, **Claude Code**, **Cursor**, **Codex**)?
Open [`init_prompt.md`](init_prompt.md), paste it in, send your footage + format name, and let the agent handle the session loop.

`setup_relut.py` merges cleanly into existing MCP JSON configs without wiping your other servers (and leaves a `.bak` backup first). For a custom config path:

```bash
python scripts/setup_relut.py --mcp-config ~/.cursor/mcp.json --skill-dir ~/.cursor/skills/relut
```

### Run it straight from the CLI (no agent required)

```bash
relut trace graded.mp4 --profile apple_log_2 --out look.cube --frames 36 --width 640
relut serve --port 8000     # local showcase & studio backend
relut mcp                   # stdio MCP server
relut setup                 # same as scripts/setup_relut.py
```

Need FFmpeg first?
`winget install Gyan.FFmpeg` (Windows) &middot; `brew install ffmpeg` (macOS) &middot; `sudo apt install ffmpeg` (Linux)

Full flag & API reference lives in [`docs/CLI_AND_WEB.md`](docs/CLI_AND_WEB.md).

---

## How it actually works

```text
  graded clip(s)
        │
        ▼
  [ 01  STAGE 1 ]   Floor/ceiling envelope → 3-zone color constancy
                    → analytical inverse curve + highlight shoulder
                    (optional ~12K-param PyTorch residual if trained)
        │
        ▼
  [ 02  STAGE 2 ]   Ridge polynomial prior → sparse tetrahedral IRLS
                    with inverse-sqrt bin weighting so rare hues survive
        │
        ▼
  [ 03  MCP LOOP ]  cache.npz scoring (<1s/edit) → niche-hue finder
                    → damped HSV edits + harmonization + KEEP/REVERT gate
        │
        ▼
  clean 33×33×3 .cube  +  v0_base.cube  +  .report.json  +  QA sheet PNG
```

Deep dive in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

<details>
<summary><strong>See all 14 MCP tools</strong></summary>

<br />

- **Session workflow:** `start_lut_session`, `extract_and_diagnose`, `measure_niche_color_error`, `apply_session_edit`, `auto_polish_lut`, `rollback_session`, `get_session_history`, `finalize_lut`
- **Visual checks:** `render_qa_sheet`, `view_preview_image` (returns an inline PNG for vision-capable clients)
- **Standalone utilities:** `list_supported_profiles`, `inspect_lut`, `diagnose_lut`, `extract_frame`

Also ships workflow `instructions`, the `relut://profiles` resource, and the `relut_lut_extraction_prompt` prompt.

</details>

<details>
<summary><strong>Repository layout</strong></summary>

<br />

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
  web/                          # FastAPI backend (static UI ignored)
  session.py                    # cached session workspace & keep/revert gate
  mcp_server.py                 # 14-tool MCP server (v0.2.0)
  pipeline.py                   # single/multi-clip runner
  setup_helper.py               # setup logic
  cli.py                        # `relut` command
tests/                          # unit, oracle, API, MCP, session & regression tests
```

</details>

<details>
<summary><strong>Logo construction sheet (ISO 30&deg; spec)</strong></summary>

<br />

<img src="docs/assets/brand/logo-spec-sheet.svg" alt="RELUT logo isometric construction sheet showing extruded rare-hue voxel, tetrahedral slice, HSV target node, and reverse Log curve" width="100%" />

</details>

---

## Testing & contributing

```bash
python -m pytest -q tests/
```

Last run: **`25 passed`** (1 upstream `anyio` deprecation warning). Tests that depend on local `RAW/` or `LUTs/` sample files skip gracefully on fresh clones.

- Found a bug or want to add Sony S-Log3 / ARRI LogC4 / V-Log? Read [`CONTRIBUTING.md`](CONTRIBUTING.md).
- Stuck on Windows, FFmpeg seeking, or MCP registration? Check [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).
- Release history: [`CHANGELOG.md`](CHANGELOG.md).

---

<div align="center">
  <p><sub>MIT License &middot; <a href="LICENSE">LICENSE</a> &middot; Made for editors chasing the exact green.</sub></p>
</div>
