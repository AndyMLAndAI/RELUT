"""FFmpeg / FFprobe wrappers for 10/16-bit decoding, sampling, and reference LUT grading."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    duration: float
    nb_frames: int
    codec_name: str
    pix_fmt: str
    is_image: bool = False


def probe_video(path: str | Path) -> VideoInfo:
    """Inspect video or image metadata using ffprobe / OpenCV."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input media not found: {p}")

    if p.suffix.lower() in IMAGE_EXTENSIONS:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to read image: {p}")
        h, w = img.shape[:2]
        if img.dtype == np.uint16:
            pix_fmt = "rgb48le" if img.ndim == 3 else "gray16le"
        elif img.ndim == 2:
            pix_fmt = "gray8"
        elif img.shape[2] == 4:
            pix_fmt = "rgba32"
        else:
            pix_fmt = "rgb24"
        return VideoInfo(
            path=p,
            width=int(w),
            height=int(h),
            fps=1.0,
            duration=0.0,
            nb_frames=1,
            codec_name=p.suffix.lstrip("."),
            pix_fmt=pix_fmt,
            is_image=True,
        )

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "v:0",
        str(p),
    ]
    raw = subprocess.check_output(cmd)
    meta = json.loads(raw.decode("utf-8"))
    streams = meta.get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {p}")
    st = streams[0]
    fmt = meta.get("format", {})

    fps_str = str(st.get("r_frame_rate") or st.get("avg_frame_rate") or "24/1")
    try:
        if "/" in fps_str:
            num_s, den_s = fps_str.split("/", 1)
            den_v = float(den_s)
            fps = float(num_s) / den_v if den_v > 0.0 else 0.0
        else:
            fps = float(fps_str)
    except ValueError:
        fps = 0.0
    if not np.isfinite(fps) or fps <= 0.0:
        fps = 24.0

    dur_raw = st.get("duration") or fmt.get("duration")
    try:
        duration = float(dur_raw) if dur_raw not in (None, "", "N/A") else 0.0
    except ValueError:
        duration = 0.0
    if not np.isfinite(duration) or duration < 0.0:
        duration = 0.0
    nb_frames_raw = st.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    elif duration > 0:
        nb_frames = max(1, int(round(duration * fps)))
    else:
        nb_frames = 1

    return VideoInfo(
        path=p,
        width=int(st["width"]),
        height=int(st["height"]),
        fps=fps,
        duration=duration,
        nb_frames=nb_frames,
        codec_name=str(st.get("codec_name", "unknown")),
        pix_fmt=str(st.get("pix_fmt", "unknown")),
        is_image=False,
    )


def _decode_frames_ffmpeg(
    path: Path,
    frame_indices: list[int],
    width: int,
    height: int,
    bit_depth: int = 16,
    fps: float | None = None,
) -> np.ndarray:
    """Decode exact frame indices via ffmpeg rgb48le or rgb24 pipe.

    Uses fast input seeking (-ss + -frames:v 1) for single-frame requests and
    bounds select() chunks with -frames:v so FFmpeg stops immediately after the
    last requested frame instead of decoding to EOF.
    """
    unique_idx = sorted(set(max(0, int(i)) for i in frame_indices))
    pix_fmt = "rgb48le" if bit_depth == 16 else "rgb24"
    dtype = np.uint16 if bit_depth == 16 else np.uint8
    denom = 65535.0 if bit_depth == 16 else 255.0
    expected_per_frame = height * width * 3

    # Fast path for single-frame lookup on long videos
    if len(unique_idx) == 1 and fps is not None and fps > 0.0:
        idx = unique_idx[0]
        seek_s = max(0.0, idx / fps)
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{seek_s:.4f}",
            "-i",
            str(path),
            "-vf",
            f"scale={width}:{height}:flags=lanczos",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-",
        ]
        raw = subprocess.check_output(cmd)
        arr = np.frombuffer(raw, dtype=dtype)
        if len(arr) >= expected_per_frame:
            return (arr[:expected_per_frame].reshape(1, height, width, 3) / denom).astype(np.float32)

    chunks: list[np.ndarray] = []
    chunk_size = 48
    for start in range(0, len(unique_idx), chunk_size):
        sub = unique_idx[start : start + chunk_size]
        select_expr = "+".join(f"eq(n\\,{i})" for i in sub)
        vf = f"select='{select_expr}',scale={width}:{height}:flags=lanczos"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(len(sub)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-",
        ]
        raw = subprocess.check_output(cmd)
        arr = np.frombuffer(raw, dtype=dtype)
        n_decoded = len(arr) // expected_per_frame
        if n_decoded > 0:
            chunks.append(
                (arr[: n_decoded * expected_per_frame].reshape(n_decoded, height, width, 3) / denom).astype(np.float32)
            )

    if not chunks:
        raise RuntimeError(f"FFmpeg decoded 0 frames from {path} (indices={unique_idx[:8]}...)")
    return np.concatenate(chunks, axis=0)


def decode_sequence_ffmpeg(
    path: Path,
    fps_out: float,
    width: int,
    height: int,
    max_frames: int = 240,
) -> np.ndarray:
    """Decode a sequential preview clip via fps filter in a single fast FFmpeg pass."""
    if fps_out <= 0.0:
        raise ValueError(f"fps_out must be > 0, got {fps_out}")
    if width < 2 or height < 2:
        raise ValueError(f"Invalid target dimensions {width}x{height}")
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"fps={fps_out:.4f},scale={width}:{height}:flags=lanczos",
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    per_frame = height * width * 3
    n = len(arr) // per_frame
    if n == 0:
        raise RuntimeError(f"FFmpeg decoded 0 sequential frames from {path}")
    return (arr[: n * per_frame].reshape(n, height, width, 3) / 255.0).astype(np.float32)


def sample_frames(
    path: str | Path,
    num_frames: int = 24,
    max_width: int | None = 480,
    bit_depth: int = 16,
    frame_indices: list[int] | None = None,
) -> tuple[np.ndarray, list[int], VideoInfo]:
    """Sample frames evenly across a video (or load a single image) in float32 RGB [0, 1]."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if bit_depth not in (8, 16):
        raise ValueError(f"bit_depth must be 8 or 16, got {bit_depth}")
    if max_width is not None and max_width < 2:
        raise ValueError(f"max_width must be >= 2, got {max_width}")
    info = probe_video(path)
    if max_width is not None and info.width > max_width:
        target_w = int(max_width)
        target_h = max(2, int(round(info.height * (target_w / info.width))) // 2 * 2)
    else:
        target_w, target_h = info.width, info.height

    if info.is_image:
        img = cv2.imread(str(info.path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to read image: {info.path}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.dtype == np.uint16:
            arr = img.astype(np.float32) / 65535.0
        elif img.dtype in (np.float32, np.float64):
            arr = np.clip(img.astype(np.float32), 0.0, 1.0)
        else:
            arr = img.astype(np.float32) / 255.0
        if (target_w, target_h) != (info.width, info.height):
            arr = cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return arr[None, ...], [0], info

    if frame_indices is None:
        total = max(1, info.nb_frames)
        k = min(num_frames, total)
        if k == 1:
            indices = [total // 2]
        else:
            # Avoid very first/last fade frames when clip has >10 frames
            lo = 1 if total > 10 else 0
            hi = total - 2 if total > 10 else total - 1
            indices = sorted(set(int(round(x)) for x in np.linspace(lo, hi, k)))
    else:
        if len(frame_indices) == 0:
            raise ValueError("frame_indices must not be empty")
        max_idx = max(0, info.nb_frames - 1)
        indices = sorted(set(max(0, min(max_idx, int(i))) for i in frame_indices))

    frames = _decode_frames_ffmpeg(info.path, indices, target_w, target_h, bit_depth=bit_depth, fps=info.fps)
    return frames, indices[: frames.shape[0]], info


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Two-level escaping for a file path passed to an FFmpeg filter option like lut3d=file=..."""
    posix = str(path.resolve()).replace("\\", "/")
    # Level 1: AVOption parser (escape \, :, ')
    lvl1 = posix.replace("\\", r"\\").replace(":", r"\:").replace("'", r"\'")
    # Level 2: filtergraph parser (escape \, :, ', ,, ;, [, ], =, space)
    for ch in ("\\", ":", "'", ",", ";", "[", "]", "=", " "):
        lvl1 = lvl1.replace(ch, "\\" + ch)
    return lvl1


def grade_video_with_ffmpeg(
    input_path: str | Path,
    cube_path: str | Path,
    output_path: str | Path,
    interp: str = "tetrahedral",
    crf: int = 16,
    max_width: int | None = None,
) -> Path:
    """Apply a .cube 3D LUT to a video or image via FFmpeg lut3d=interp=tetrahedral."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lut_str = _escape_ffmpeg_filter_path(Path(cube_path))
    info = probe_video(input_path)
    is_img_out = info.is_image or out.suffix.lower() in IMAGE_EXTENSIONS
    filters = [f"lut3d=file={lut_str}:interp={interp}"]
    if max_width is not None:
        if max_width < 2:
            raise ValueError(f"max_width must be >= 2, got {max_width}")
        if is_img_out:
            filters.insert(0, f"scale='min({int(max_width)},iw)':-1:flags=lanczos")
        else:
            filters.insert(0, f"scale='trunc(min({int(max_width)},iw)/2)*2':-2:flags=lanczos")
    elif not is_img_out and (info.width % 2 != 0 or info.height % 2 != 0):
        filters.insert(0, "scale='trunc(iw/2)*2':'trunc(ih/2)*2':flags=lanczos")
    vf = ",".join(filters)

    if is_img_out:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(input_path), "-vf", vf, str(out)]
    else:
        audio_args = ["-c:a", "copy"]
        if out.suffix.lower() == ".mp4" and Path(input_path).suffix.lower() not in {".mp4", ".mov", ".m4v"}:
            audio_args = ["-c:a", "aac", "-b:a", "192k"]
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(input_path),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            *audio_args,
            str(out),
        ]
    subprocess.run(cmd, check=True)
    return out


def export_frames_as_video(
    frames: np.ndarray,
    output_path: str | Path,
    fps: float = 24.0,
    crf: int = 16,
) -> Path:
    """Encode an (N, H, W, 3) float32 [0, 1] RGB sequence to an MP4 preview video."""
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"Expected non-empty (N, H, W, 3) frames, got {arr.shape}")
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps}")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = arr.shape
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    vf_args = ["-vf", "scale='trunc(iw/2)*2':'trunc(ih/2)*2'"] if (w % 2 != 0 or h % 2 != 0) else []
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        *vf_args,
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    proc = subprocess.run(cmd, input=u8.tobytes(), check=True)
    _ = proc
    return out
