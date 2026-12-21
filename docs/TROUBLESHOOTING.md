# Troubleshooting

## `ffmpeg` or `ffprobe` not found

`relut setup` checks both binaries on `PATH`. Install FFmpeg and open a new terminal:

- Windows: `winget install Gyan.FFmpeg`
- macOS: `brew install ffmpeg`
- Linux (Debian/Ubuntu): `sudo apt install ffmpeg`

## `ModuleNotFoundError: No module named 'mcp.server.mcpserver'`

You have `mcp 1.x` installed. RELUT requires `mcp>=2.0`:

```bash
python -m pip install -U "mcp>=2.0"
```

## `relut` or `pytest` not found on Windows PATH

Python's user `Scripts` directory might not be on `PATH`. Use module invocations instead:

```bash
python -m relut.cli --help
python -m pytest -q tests/
```

## Agent doesn't see the new RELUT MCP tools after setup

Most MCP clients only read their config on startup. Restart/reload your editor or agent after `scripts/setup_relut.py` updates its JSON config. You can confirm the server itself works by running:

```bash
python scripts/setup_relut.py --no-install --no-mcp --no-skill
```

## My `.cube` looks great on the source clip, weird on other clips

Usually means one of two things:
1. The source clip barely had certain colors (greens, reds, magentas), so those corners were extrapolated. Run `diagnose_lut` or use `auto_polish_lut` / `measure_niche_color_error` on a shot that actually contains those colors.
2. You traced a Rec.709 clip with `apple_log_2` (or vice versa). Re-run with the matching profile.

## FFmpeg fails with weird paths containing spaces, `'`, `[`, or `,`

RELUT escapes paths for `lut3d=file=...` automatically in `src/relut/video/io.py` (`_escape_ffmpeg_filter_path`). If you invoke `ffmpeg` manually on Windows, remember FFmpeg's filtergraph parses `:` and `'` twice.

## `edit` keeps returning `REVERT`

That's the keep/revert gate working — it blocked an edit that added tone inversions, dropped accuracy more than `0.60%`, or hurt the composite score. Check `reason` and `deltas_vs_parent`, then either try a gentler `strength` (e.g., `auto_polish_lut(strength="gentle")`) or pass `auto_keep_gate=False` only when you intentionally want a stylistic look change.

## Monochrome / B&W footage looks odd after editing

Don't run `hue_region` edits or hue harmonization on monochrome clips. `extract_and_diagnose` sets `is_monochrome: true`; stick to `clean_neutrals` and light `smooth` if needed.

## Missing `python-multipart` when running the web UI

Install the package normally with dependencies (`python -m pip install -e .`), or install it directly: `python -m pip install python-multipart`.
