---
name: relut
description: Extract, polish, and check 33x33x3 .cube 3D LUTs from graded footage (Apple Log 2, Apple Log, or Rec.709) using the RELUT MCP server. Use when the user hands over graded clips or frames and wants a clean, cohesive .cube LUT, including fixing rare/under-represented colors.
---

# RELUT skill

Always use the session tools instead of inventing `.cube` paths by hand. Every session caches decoded frames on disk, versions every edit (`v0_base`, `v1_...`), scores edits in under a second, and rejects bad edits automatically.

Extra references (open only when you need them):
- Hue angles, family recipes, red flags: [color_family_guide.md](references/color_family_guide.md)
- Example multi-clip run: [worked_example.md](references/worked_example.md)

## Workflow

```text
User gives graded clip(s)/image(s) + format (+ optional name/notes)
  │
  ├─ Format unclear? Ask once: apple_log_2 | apple_log | rec709
  │
  ▼
1. start_lut_session(footage_paths, profile, look_name)
  │
  ▼
2. extract_and_diagnose(session_id, frames_per_clip=..., max_width=...)
   -> creates v0_base.cube, caches frames, checks cohesion, finds niche frames, returns next_actions
  │
  ├─ is_monochrome == true? Skip step 3 and go straight to step 4.
  │
  ▼
3. For each sparse hue in niche_frames (up to 3):
   measure_niche_color_error(session_id, target_hue_deg)
   ├─ MATCHED or NO_PIXELS -> skip
   └─ ADJUST -> apply_session_edit(session_id, edit="hue_region", **suggested_edit)
                trust the KEEP / REVERT verdict
  │
  ▼
4. auto_polish_lut(session_id, strength="balanced", protect_skin=True)
   -> runs only the steps the LUT actually needs (harmonize -> clean_neutrals -> smooth)
   -> retries once at 0.5x if the first pass drops accuracy > 0.60%
   -> if still REVERT and outliers remain, try strength="gentle"
  │
  ▼
5. render_qa_sheet(session_id, compare_to="base")
   -> if you have vision, call view_preview_image(contact_sheet_path)
   -> check hero frame, niche-hue pixels (yellow outline), skin tones, and Diff x6 panel
  │
  ├─ Want one more small fix? (4–5 edits total max)
  │    apply_session_edit(...) -> render_qa_sheet again
  │    worse? rollback_session(session_id, version="best")
  │
  ▼
6. finalize_lut(session_id, title=...)
   -> returns final .cube path, before/after scores, .report.json, QA contact sheet
```

## Profiles and quality presets

| What the user says | `profile` |
|---|---|
| iPhone 17 Pro / Apple Log 2 / Apple Wide Gamut | `apple_log_2` |
| iPhone 15/16 Pro / Apple Log / BT.2020 | `apple_log` |
| Rec.709 / sRGB / "normal video" / creative look | `rec709` |

`extract_and_diagnose` settings:
- Quick test: `frames_per_clip=16, max_width=480, max_samples=90000`
- Normal (default): `frames_per_clip=20, max_width=640, max_samples=120000`
- High quality (4K final): `frames_per_clip=36..48, max_width=960, max_samples=200000, irls_iters=5`

## Rules that matter

- **Measure before editing.** Call `measure_niche_color_error` before touching a hue. Don't guess `hue_shift_deg` or `sat_scale`.
- **Don't fight the gate.** Leave `auto_keep_gate=True` unless the user explicitly asks to change the look away from the footage.
- **Protect skin (`15–45°`).** Keep `protect_skin=True` on `harmonize` / `auto_polish_lut` and check the skin row on the QA sheet.
- **Actually look at the QA sheet.** Call `view_preview_image` if your client supports images.
- **Know when to stop.** Max 4–5 edits. If `composite_score` moves less than `0.25`, you're done.
- **B&W footage:** don't boost saturation or harmonize hues — only clean the neutral axis and smooth kinks if needed.
- **Mixed formats:** if the user drops a mix of Log and Rec.709 clips, warn them and stop before pooling them into one cube.

## When to ask instead of guessing

- The format isn't stated and can't be told safely.
- The user wants a stylistic tweak (warmer greens, cleaner shadows, etc.) that pulls away from the literal grade — confirm once, then pass `auto_keep_gate=False` for that specific edit.

## What to report at the end

```markdown
- **LUT:** `<final_cube_path>` (`33×33×3`, `<profile>`)
- **QA sheet:** `<qa_contact_sheet>` (Original | v0_base | final | Diff ×6)

| Metric | Base (`v0_base`) | Final (`<win_id>`) | Change |
|---|---:|---:|---:|
| Round-trip accuracy | `X.XX%` | `X.XX%` | `±X.XX%` |
| Cohesion score | `XX.X/100` | `XX.X/100` | `±X.X` |
| Composite score | `XX.X/100` | `XX.X/100` | `±X.X` |
| Neutral inversions | `N` | `0` | — |
| Smoothness (`lap_p99`) | `0.XXXX` | `0.XXXX` | — |

Kept / reverted edits: one short line per step.
Usage note: load the `.cube` in Resolve / Premiere / Final Cut / CapCut with input color space `<profile>`.
```
