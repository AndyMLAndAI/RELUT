# CLI and Web Studio

## CLI (`relut`)

If `relut` isn't on `PATH` on Windows, run `python -m relut.cli ...` instead.

### `relut trace`

Trace a `.cube` LUT directly from a video or image.

```bash
relut trace input.mp4 --profile apple_log_2 --out look.cube --frames 36 --width 640
```

Flags:
- `--profile`: `apple_log_2` (default), `apple_log`, or `rec709`
- `--out`: output `.cube` path (required)
- `--export-log`: optional path to write reconstructed Log preview (`.mp4` for video, `.png` for image)
- `--frames`: frames sampled across video (default `24`, must be `>= 1`)
- `--width`: working width (default `480`, must be `>= 2`)
- `--algo-only`: force deterministic Stage 1 even if a checkpoint exists
- `--ckpt`: custom Stage 1 sprinkles checkpoint path

Prints JSON summary with `roundtrip`, `gamut_coverage_pct`, `fit_mae`, `is_monochrome`, and actual `mode` used.

### `relut setup`

Install/verify package, check `ffmpeg`/`ffprobe`, register the MCP server in detected client configs (making `.bak` backups), and install `skills/relut/`.

```bash
relut setup
relut setup --no-install --no-mcp --no-skill   # health check only
relut setup --mcp-config /path/to/mcp.json --skill-dir /path/to/skills/relut
```

### `relut mcp`

Starts the stdio MCP server (`relut.mcp_server:main`). Normally launched by your MCP client, not manually.

### `relut serve`

Starts the local FastAPI web studio:

```bash
relut serve --host 127.0.0.1 --port 8000
```

### `relut train`

Trains the optional Stage 1 AI sprinkles residual module on `RAW/*.mov` + `LUTs/*.cube`:

```bash
relut train --epochs 24 --num-episodes 280 --batch-size 8
```

## Web Studio API (`src/relut/web/app.py`)

| Method | Path | What it does |
|---|---|---|
| `GET` | `/` | Serves the static UI (`src/relut/web/static/index.html`) |
| `GET` | `/api/profiles` | Returns supported/planned profiles and any `.mov` files inside `RAW/` |
| `POST` | `/api/jobs` | Multipart upload (`file`, `profile`, `mode`, `num_frames`, `export_log`) — returns `{job_id}` |
| `GET` | `/api/jobs/{job_id}` | Job progress, status (`queued` / `running` / `done` / `error`), metrics, and histograms |
| `GET` | `/api/jobs/{job_id}/preview/{name}` | PNG preview for `graded`, `algo_log`, `reconstructed_log`, `roundtrip`, or `raw_test_graded` |
| `GET` | `/api/jobs/{job_id}/cube` | Downloads the recovered `.cube` file |
| `GET` | `/api/jobs/{job_id}/log-video` | Downloads the reconstructed Log preview (`.mp4` for video, `.png` for images) |
| `POST` | `/api/jobs/{job_id}/test-raw` | Applies the recovered `.cube` to a selected clip in `RAW/` via FFmpeg `lut3d` |

Jobs are kept in memory and files are written under `runs/<job_id>/`. Job IDs are strictly validated as hex (`8–32` chars), uploads are sanitized to basenames, and `raw_name` is constrained to `RAW/`.
