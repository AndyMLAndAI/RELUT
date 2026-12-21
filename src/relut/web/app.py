"""FastAPI studio backend for RELUT."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import re
import shutil
import threading
import uuid
import cv2
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from relut.color.profiles import get_log_profile, list_log_profiles
from relut.pipeline import DEFAULT_CKPT, RelutPipeline
from relut.video.io import IMAGE_EXTENSIONS, grade_video_with_ffmpeg, sample_frames

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
RUNS_DIR = Path("runs")
RAW_DIR = Path("RAW")
_JOB_ID_RE = re.compile(r"^[a-f0-9]{8,32}$")

app = FastAPI(title="RELUT Studio", version="0.2.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


def _validate_job_id(job_id: str) -> str:
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID")
    return job_id


def _sanitize_upload_filename(raw_name: str | None) -> str:
    name = (raw_name or "").replace("\\", "/").split("/")[-1].strip()
    if not name or name in {".", ".."}:
        return "graded_input.mp4"
    return name


def _compute_histograms(img: np.ndarray, bins: int = 32) -> dict[str, list[float]]:
    out = {}
    for idx, ch in enumerate(["r", "g", "b"]):
        hist, _ = np.histogram(np.clip(img[..., idx], 0.0, 1.0), bins=bins, range=(0.0, 1.0))
        norm = hist.astype(np.float32) / max(float(hist.max()), 1.0)
        out[ch] = [round(float(v), 4) for v in norm]
    return out


def _run_job(
    job_id: str,
    input_path: Path,
    profile_name: str,
    use_sprinkles: bool,
    num_frames: int,
    export_log: bool,
) -> None:
    job_dir = RUNS_DIR / job_id
    cube_path = job_dir / f"{input_path.stem}_retraced_{profile_name}.cube"
    preview_dir = job_dir / "previews"
    is_image = input_path.suffix.lower() in IMAGE_EXTENSIONS
    log_ext = ".png" if is_image else ".mp4"
    log_out = (job_dir / f"{input_path.stem}_reconstructed_{profile_name}{log_ext}") if export_log else None

    def _progress(label: str, pct: int) -> None:
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id]["stage_label"] = label
                _JOBS[job_id]["progress"] = pct

    try:
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "running"
        pipe = RelutPipeline(
            profile_name=profile_name,
            checkpoint_path=DEFAULT_CKPT,
            use_sprinkles=use_sprinkles,
        )
        res = pipe.trace_video(
            input_path,
            cube_path,
            num_frames=num_frames,
            max_width=480,
            export_log_path=log_out,
            preview_dir=preview_dir,
            progress_cb=_progress,
        )
        mid = len(res.graded_sample_frames) // 2
        histograms = {
            "graded": _compute_histograms(res.graded_sample_frames[mid]),
            "log": _compute_histograms(res.reconstructed_log_frames[mid]),
            "roundtrip": _compute_histograms(res.roundtrip_graded_frames[mid]),
        }
        summary = res.summary_dict()
        summary["histograms"] = histograms
        summary["mode"] = "Algorithm + AI Sprinkles" if (use_sprinkles and pipe.reconstructor.sprinkles is not None) else "Algorithm Only"

        with _JOBS_LOCK:
            _JOBS[job_id].update(
                {
                    "status": "done",
                    "progress": 100,
                    "stage_label": "Complete",
                    "result": summary,
                    "cube_path": str(cube_path),
                    "log_video_path": str(res.exported_log_video) if res.exported_log_video else None,
                    "preview_dir": str(preview_dir),
                }
            )
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id].update(
                {
                    "status": "error",
                    "stage_label": "Error",
                    "error": str(exc),
                }
            )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse(
            content="<h1>RELUT API</h1><p>Static UI is not included in this checkout. See <code>/api/profiles</code>.</p>",
            status_code=200,
        )
    html = index_path.read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.get("/api/profiles")
def api_profiles() -> dict:
    raw_clips = (
        sorted(p.name for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".mov")
        if RAW_DIR.exists()
        else []
    )
    return {
        "profiles": [asdict(p) for p in list_log_profiles()],
        "raw_samples": raw_clips,
    }


@app.post("/api/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    profile: str = Form("apple_log_2"),
    mode: str = Form("algo_plus_ai"),
    num_frames: int = Form(24),
    export_log: bool = Form(True),
) -> dict:
    try:
        get_log_profile(profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = uuid.uuid4().hex[:12]
    job_dir = RUNS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_upload_filename(file.filename)
    in_path = job_dir / safe_name

    with in_path.open("wb") as out_fh:
        shutil.copyfileobj(file.file, out_fh)

    use_sprinkles = mode != "algo_only"
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "filename": safe_name,
            "profile": profile,
            "status": "queued",
            "progress": 5,
            "stage_label": "Queued",
        }

    background_tasks.add_task(
        _run_job,
        job_id,
        in_path,
        profile,
        use_sprinkles,
        max(1, min(int(num_frames), 64)),
        bool(export_log),
    )
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    _validate_job_id(job_id)
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs/{job_id}/preview/{name}")
def get_preview(job_id: str, name: str) -> FileResponse:
    _validate_job_id(job_id)
    allowed = {"graded", "algo_log", "reconstructed_log", "roundtrip", "raw_test_graded"}
    if name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown preview")
    p = (RUNS_DIR / job_id / "previews" / f"{name}.png").resolve()
    if RUNS_DIR.resolve() not in p.parents or not p.exists():
        raise HTTPException(status_code=404, detail="Preview not ready")
    return FileResponse(p, media_type="image/png")


@app.get("/api/jobs/{job_id}/cube")
def download_cube(job_id: str) -> FileResponse:
    _validate_job_id(job_id)
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or "cube_path" not in job:
        raise HTTPException(status_code=404, detail="LUT not ready")
    p = Path(job["cube_path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="LUT file missing")
    return FileResponse(p, filename=p.name, media_type="text/plain")


@app.get("/api/jobs/{job_id}/log-video")
def download_log_video(job_id: str) -> FileResponse:
    _validate_job_id(job_id)
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or not job.get("log_video_path"):
        raise HTTPException(status_code=404, detail="Reconstructed Log preview not available")
    p = Path(job["log_video_path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="Reconstructed Log file missing")
    media_type = "image/png" if p.suffix.lower() == ".png" else "video/mp4"
    return FileResponse(p, filename=p.name, media_type=media_type)


@app.post("/api/jobs/{job_id}/test-raw")
def test_on_raw(job_id: str, raw_name: str = Form(...)) -> dict:
    _validate_job_id(job_id)
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job or job.get("status") != "done" or "cube_path" not in job:
        raise HTTPException(status_code=404, detail="LUT not ready")
    if not RAW_DIR.exists():
        raise HTTPException(status_code=404, detail="RAW samples directory not found")
    safe_raw = _sanitize_upload_filename(raw_name)
    raw_path = (RAW_DIR / safe_raw).resolve()
    if not raw_path.exists() or raw_path.parent != RAW_DIR.resolve():
        raise HTTPException(status_code=404, detail="RAW sample not found")

    pdir = RUNS_DIR / job_id / "previews"
    pdir.mkdir(parents=True, exist_ok=True)
    raw_frame, _, _ = sample_frames(raw_path, num_frames=1, max_width=640, bit_depth=16)
    raw_png = pdir / "raw_test_in.png"
    out_png = pdir / "raw_test_graded.png"
    bgr = np.round(np.clip(raw_frame[0, ..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(raw_png), bgr):
        raise HTTPException(status_code=500, detail="Failed to write intermediate RAW frame")
    try:
        grade_video_with_ffmpeg(raw_png, job["cube_path"], out_png)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"FFmpeg grading failed: {exc}") from exc
    return {"preview_url": f"/api/jobs/{job_id}/preview/raw_test_graded?t={uuid.uuid4().hex[:6]}"}
