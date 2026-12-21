# init_prompt.md

Copy the block below and paste it into your AI agent the first time you use RELUT.

```text
Set up RELUT on this machine and help me extract a .cube LUT from my footage.

1. Check if we're already inside the RELUT repo. If not, clone it or ask me where it is. Then read `skills/relut/SKILL.md`.
2. Run setup:
   python scripts/setup_relut.py
   (If the package is already installed, `python -m relut.setup_helper` does the same thing.)
   - If your client's MCP config or skills folder wasn't detected automatically, pass `--mcp-config <path>` and/or `--skill-dir <path>`, or use the `mcp_config_snippet` printed in the output.
   - Make sure `ffmpeg`, `ffprobe`, the `relut` MCP server, and the `relut` skill all pass. If `ffmpeg` is missing, give me the install command for my OS before doing anything else.
   - If your client needs a restart or reload to pick up the new MCP tools, tell me clearly so I can do that first.
3. Once everything checks out, ask me for:
   - the path(s) to the graded video(s) or image(s)
   - the source format (`Apple Log 2`, `Apple Log`, or `Rec.709`)
   - an optional name or mood note for the final LUT
4. After I send those, follow `skills/relut/SKILL.md` with the session MCP tools:
   - `start_lut_session(footage_paths, profile, look_name)`
   - `extract_and_diagnose(session_id)` to build `v0_base.cube`, cache frames, check cohesion, and find the best frames for rare colors
   - for each sparse/niche color (skip if B&W): `measure_niche_color_error(session_id, target_hue_deg)`, then pass its `suggested_edit` to `apply_session_edit(edit="hue_region", ...)`
   - `auto_polish_lut(session_id, strength="balanced", protect_skin=True)` to harmonize outlier hues, clean neutral grays, and smooth kinks (it keeps or reverts automatically)
   - `render_qa_sheet(session_id, compare_to="base")` and open the PNG with `view_preview_image` if you can view images
   - keep it to 4–5 edits max; use `rollback_session` if anything gets worse, then run `finalize_lut(session_id)`
5. Hand back the final `.cube` path, a before/after metrics table, a short note on what was kept vs reverted, and the QA contact sheet path.
```

## Optional follow-ups

Once your clips are in, you can add plain notes like:
- "The greens barely show up — keep them slightly muted/olive like the rest of the clip."
- "Don't mess with skin tones."
- "Keep the shadows neutral, no teal cast."
- "Save the final file as `Desert_Drive__Apple_Log_2.cube`."
