# Worked example (multi-clip Apple Log 2)

A realistic session from start to finish in 7 calls.

## Prompt from the user
> Here are two graded Apple Log 2 clips from San Francisco: `sf_01.mov` and `sf_02.mov`. Make a LUT called `SF_Autumn_Film`. There aren't many trees in the first clip, so double-check the greens.

## Calls

1. Start a session:
```json
start_lut_session(
  footage_paths=["/path/sf_01.mov", "/path/sf_02.mov"],
  profile="apple_log_2",
  look_name="SF_Autumn_Film"
)
```
Returns `session_id: "SF_Autumn_Film_a1b2c3"`.

2. Extract `v0_base.cube`, cache frames, diagnose, and locate rare-color frames:
```json
extract_and_diagnose(session_id="SF_Autumn_Film_a1b2c3", frames_per_clip=24, max_width=640)
```
Example output (shortened):
- `verdict: "NEEDS_POLISH"`
- `scores`: `roundtrip_acc_pct: 99.6`, `cohesion_score: 64.2`, `composite_score: 85.4`, `inversions: 0`, `laplacian_p99: 0.121`
- `coverage`: `strong_hues: ["oranges", "blues"]`, `sparse_hues: ["greens"]`, `absent_hues: ["magentas", "violets"]`
- `niche_frames.greens`: `sf_02.mov`, frame `42` (`1.1%` green pixels)

3. Measure the green error instead of guessing:
```json
measure_niche_color_error(session_id="SF_Autumn_Film_a1b2c3", target_hue_deg=120)
```
Returns `verdict: "ADJUST"`, `#4A694F -> target #5A6B47` (`hue_err=-9.2°`, `sat_ratio=1.12x`, `luma_err=+0.014`), plus a damped `suggested_edit`.

4. Apply that suggested edit:
```json
apply_session_edit(
  session_id="SF_Autumn_Film_a1b2c3",
  edit="hue_region",
  label="greens_fix",
  target_hue_deg=129.0,
  hue_width_deg=45.0,
  hue_shift_deg=-7.36,
  sat_scale=1.096,
  luma_shift=0.0112
)
```
Returns `verdict: "KEEP"`, `version: "v1_greens_fix"`, `composite_score: 85.9`.

5. Run the conditional polish pass (harmonize anchored to `oranges` + `blues`, skin protected, plus light smoothing):
```json
auto_polish_lut(session_id="SF_Autumn_Film_a1b2c3", strength="balanced", protect_skin=True)
```
Returns `verdict: "KEEP"`, `version: "v2_auto_balanced"`:
- `roundtrip_acc_pct`: `99.2` (`-0.4%`, inside the allowed limit)
- `cohesion_score`: `91.4` (`+27.2`)
- `composite_score`: `96.1` (`+10.7`)
- `laplacian_p99`: `0.036`

6. Render and inspect the multi-row QA sheet (hero, greens with yellow outline, skin, clip 2):
```json
render_qa_sheet(session_id="SF_Autumn_Film_a1b2c3", compare_to="base")
view_preview_image(image_path="<contact_sheet_path>")
```
The `Diff ×6` column should be quiet on skin and sky and clean across the polished foliage/extrapolated regions.

7. Export the final cube and report:
```json
finalize_lut(session_id="SF_Autumn_Film_a1b2c3", title="SF Autumn Film (Apple Log 2)")
```
Writes `SF_Autumn_Film__apple_log_2.cube`, `SF_Autumn_Film__apple_log_2.report.json`, and the final QA contact sheet.
