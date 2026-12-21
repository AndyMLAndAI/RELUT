"""Tests verifying Python tetrahedral interpolation matches FFmpeg lut3d."""

from pathlib import Path
import subprocess
import numpy as np
import pytest
import torch
from relut.color.cube_io import (
    apply_lut_tetrahedral,
    apply_lut_tetrahedral_torch,
    load_cube,
)

WORKSPACE = Path(__file__).resolve().parents[1]


def test_tetrahedral_numpy_matches_torch():
    lut_path = WORKSPACE / "LUTs" / "Bright___Airy__Apple_Log_2_.cube"
    if not lut_path.exists():
        pytest.skip("Local LUT sample file not present")
    lut = load_cube(lut_path)
    rng = np.random.default_rng(42)
    pts = rng.uniform(0.0, 1.0, size=(32, 32, 3)).astype(np.float32)
    out_np = apply_lut_tetrahedral(lut, pts)
    out_pt = apply_lut_tetrahedral_torch(
        torch.from_numpy(lut.table),
        torch.from_numpy(pts),
    ).numpy()
    assert np.max(np.abs(out_np - out_pt)) < 1e-5


def test_tetrahedral_matches_ffmpeg_lut3d(tmp_path):
    lut_path = WORKSPACE / "LUTs" / "Cinematic_Teal___Orange__Apple_Log_2_.cube"
    if not lut_path.exists():
        pytest.skip("Local LUT sample file not present")
    lut = load_cube(lut_path)
    # Create deterministic 64x64 color patch gradient
    xs = np.linspace(0.05, 0.95, 64, dtype=np.float32)
    yy, xx = np.meshgrid(xs, xs, indexing="ij")
    img = np.stack([xx, yy, 0.5 * (xx + yy)], axis=-1)

    u16 = np.round(img * 65535.0).astype(np.uint16)
    in_raw = tmp_path / "in.raw"
    out_raw = tmp_path / "out.raw"
    in_raw.write_bytes(u16.tobytes())

    lut_esc = str(lut_path.resolve()).replace("\\", "/").replace(":", "\\:")
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "-s",
        "64x64",
        "-i",
        str(in_raw),
        "-vf",
        f"lut3d=file='{lut_esc}':interp=tetrahedral",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        str(out_raw),
    ]
    subprocess.run(cmd, check=True)
    ff_arr = np.frombuffer(out_raw.read_bytes(), dtype=np.uint16).reshape(64, 64, 3) / 65535.0
    py_arr = apply_lut_tetrahedral(lut, img)
    assert np.mean(np.abs(ff_arr - py_arr)) < 1e-4
    assert np.max(np.abs(ff_arr - py_arr)) < 5e-4
