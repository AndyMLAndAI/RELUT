"""Comprehensive regression tests for edge cases and bug fixes across RELUT."""

from __future__ import annotations

from pathlib import Path
import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from relut.color.cube_io import (
    apply_lut_tetrahedral,
    apply_lut_tetrahedral_torch,
    apply_lut_trilinear_torch,
    load_cube,
    save_cube,
)
from relut.color.lut_edit import (
    _rgb_to_hsv,
    edit_color_balance,
    edit_hue_region,
    inspect_lut_summary,
)
from relut.color.profiles import (
    AppleLog2Profile,
    compress_highlight_shoulder,
    delta_e_2000,
    expand_highlight_shoulder,
    primaries_to_xyz_matrix,
)
from relut.color.synthetic_luts import generate_synthetic_lut
from relut.mcp_server import (
    edit_lut_color_balance,
    extract_frame,
    preview_lut_on_footage,
    trace_lut,
)
from relut.metrics import compute_psnr, compute_ssim, evaluate_frames
from relut.pipeline import RelutPipeline
from relut.stage1.algorithm import AlgorithmicDegrader, compute_clip_statistics
from relut.stage1.dataset import PrecomputedGradedDataset
from relut.stage1.sprinkles import extract_safe_lut_features
from relut.stage2.prior import fit_canonical_forward_prior
from relut.stage2.solver import TetrahedralLUTSolver
from relut.video.io import VideoInfo, export_frames_as_video, grade_video_with_ffmpeg, sample_frames
import relut.web.app as web_app

WORKSPACE = Path(__file__).resolve().parents[1]


def _identity_table(size: int = 9) -> np.ndarray:
    g = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([rr, gg, bb], axis=-1)


def test_cube_io_validation_and_header_sanitization(tmp_path):
    # Size < 2 rejected
    with pytest.raises(ValueError, match="size must be >= 2"):
        save_cube(tmp_path / "bad_size.cube", _identity_table(1))

    # NaN rejected
    nan_tbl = _identity_table(4)
    nan_tbl[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        save_cube(tmp_path / "nan.cube", nan_tbl)

    # Header newline injection stripped
    clean_path = tmp_path / "clean.cube"
    save_cube(clean_path, _identity_table(4), title='My\nTITLE "Hacked"', comments=("line1\nEVIL 1",))
    loaded = load_cube(clean_path)
    assert loaded.size == 4
    assert "\n" not in loaded.title

    # BOM + malformed line detection
    bad_cube = tmp_path / "bad.cube"
    bad_cube.write_text("\ufeffLUT_3D_SIZE 2\n0.0 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 3 RGB values"):
        load_cube(bad_cube)

    short_domain = tmp_path / "short_domain.cube"
    short_domain.write_text("LUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid DOMAIN_MIN"):
        load_cube(short_domain)

    # Torch dtype mismatch & shape validation
    tbl_f32 = torch.from_numpy(_identity_table(5))
    pts_f64 = torch.rand(4, 3, dtype=torch.float64)
    out = apply_lut_tetrahedral_torch(tbl_f32, pts_f64)
    assert out.dtype == torch.float32
    assert out.shape == (4, 3)

    with pytest.raises(ValueError, match="Batch mismatch"):
        apply_lut_trilinear_torch(
            torch.rand(2, 3, 5, 5, 5),
            torch.rand(3, 4, 4, 3),
        )


def test_lut_edit_preserves_domain_and_validates_zone(tmp_path):
    src = tmp_path / "custom_domain.cube"
    dmin, dmax = (0.1, 0.05, 0.0), (0.9, 0.95, 1.0)
    save_cube(src, _identity_table(9), title="Custom", comments=("# keep me",), domain_min=dmin, domain_max=dmax)

    out_hue = tmp_path / "hue_out.cube"
    edit_hue_region(src, out_hue, target_hue_deg=120.0, hue_shift_deg=10.0)
    loaded_h = load_cube(out_hue)
    assert loaded_h.domain_min == dmin
    assert loaded_h.domain_max == dmax
    assert any("keep me" in c for c in loaded_h.comments)

    out_bal = tmp_path / "bal_out.cube"
    edit_color_balance(src, out_bal, zone="midtones", r_shift=0.05)
    loaded_b = load_cube(out_bal)
    assert loaded_b.domain_min == dmin
    assert loaded_b.domain_max == dmax
    assert any("keep me" in c for c in loaded_b.comments)

    info = inspect_lut_summary(out_bal)
    assert info["domain_min"] == list(dmin)
    assert "greens" in info["hue_sectors"]
    assert "cell_pct" in info["hue_sectors"]["greens"]

    with pytest.raises(ValueError, match="Invalid zone"):
        edit_color_balance(src, out_bal, zone="shadow")

    # Hue wrap bug guard: hue strictly in [0, 360)
    tiny_neg = np.array([[[1.0, 0.0, 1e-7]]], dtype=np.float32)
    h, _, _ = _rgb_to_hsv(tiny_neg)
    assert np.all((h >= 0.0) & (h < 360.0))


def test_profiles_synthetic_and_metrics_edge_cases():
    with pytest.raises(ValueError, match="non-zero"):
        primaries_to_xyz_matrix(np.array([[0.7, 0.0], [0.2, 0.8], [0.1, 0.1]]))
    with pytest.raises(ValueError, match="strictly in"):
        compress_highlight_shoulder(np.ones((2, 3)), knee=1.0)
    with pytest.raises(ValueError, match="strictly in"):
        expand_highlight_shoulder(np.ones((2, 3)), knee=0.0)

    prof = AppleLog2Profile()
    with pytest.raises(ValueError, match="display_gain"):
        prof.from_canonical_rec709(np.full((4, 3), 0.5), display_gain=0.0)

    # DeltaE 2000 finite even on saturated blues
    blues = np.array([[0.01, 0.02, 0.99], [0.011, 0.021, 0.989]])
    de = delta_e_2000(blues, blues[::-1])
    assert np.all(np.isfinite(de)) and np.all(de >= 0.0)

    # Synthetic LUT strictly in [0, 1] including high-sat B&W
    rng = np.random.default_rng(123)
    syn = generate_synthetic_lut(rng, size=17, force_monochrome=True)
    assert np.all(np.isfinite(syn)) and syn.min() >= 0.0 and syn.max() <= 1.0

    # Metrics shape check & SSIM stability on flat black/white
    a = np.zeros((16, 16, 3), dtype=np.float32)
    b = np.zeros((16, 16, 3), dtype=np.float32)
    assert compute_ssim(a, b) == pytest.approx(1.0, abs=1e-5)
    assert compute_psnr(a, b) == 100.0
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_frames(a, np.zeros((16, 15, 3), dtype=np.float32))


def test_stage1_and_stage2_degenerate_frames(tmp_path):
    algo = AlgorithmicDegrader()
    for val in (0.0, 0.5, 1.0):
        solid = np.full((2, 16, 16, 3), val, dtype=np.float32)
        x_hat, params = algo.reconstruct_log(solid)
        assert np.all(np.isfinite(x_hat))
        assert np.all(np.isfinite(params.stats_vector))
        assert params.is_monochrome
        feats = extract_safe_lut_features(solid, params)
        assert np.all(np.isfinite(feats))

    # 1-pixel tall frame previously produced NaN in compute_clip_statistics
    strip = np.linspace(0.0, 1.0, 20, dtype=np.float32).reshape(1, 1, 20, 1).repeat(3, axis=-1)
    st = compute_clip_statistics(strip)
    assert st.shape == (86,) and np.all(np.isfinite(st))

    # 3D single frame input to compute_clip_statistics
    st3 = compute_clip_statistics(strip[0])
    assert st3.shape == (86,) and np.all(np.isfinite(st3))

    # PrecomputedGradedDataset with 1-frame clip and frames_per_episode=3
    one_frame_npy = tmp_path / "one_frame.npy"
    np.save(one_frame_npy, np.full((1, 16, 16, 3), 32768, dtype=np.uint16))
    ds = PrecomputedGradedDataset([one_frame_npy], num_episodes=2, frames_per_episode=3, crop_hw=(8, 8))
    assert len(ds) == 2

    # Prior & solver on constant color + 3D reliability weights (N, H, W)
    x_const = np.full((3, 12, 12, 3), 0.4, dtype=np.float32)
    y_const = np.full((3, 12, 12, 3), 0.5, dtype=np.float32)
    rel_3d = np.ones((3, 12, 12), dtype=np.float32)
    prior = fit_canonical_forward_prior(x_const.reshape(-1, 3), y_const.reshape(-1, 3), np.ones(3 * 144), lut_size=9)
    assert np.all(np.isfinite(prior))
    solver = TetrahedralLUTSolver(lut_size=9, irls_iters=2)
    res = solver.solve(x_const, y_const, reliability_weights=rel_3d)
    assert np.all(np.isfinite(res.table))

    # Pipeline trace_from_frames accepts 3D single frame
    pipe = RelutPipeline(use_sprinkles=False, lut_size=9)
    vinfo = VideoInfo(tmp_path / "x.png", 12, 12, 1.0, 0.0, 1, "png", "rgb24", is_image=True)
    p_res = pipe.trace_from_frames(y_const[0], tmp_path / "p.cube", vinfo)
    assert p_res.lut_table.shape == (9, 9, 9, 3)


def test_video_io_rgba_and_odd_export_and_quote_cube(tmp_path):
    # 4-channel RGBA PNG must decode to 3-channel RGB
    rgba = np.zeros((31, 45, 4), dtype=np.uint8)
    rgba[..., 0] = 200  # B
    rgba[..., 1] = 100  # G
    rgba[..., 2] = 50   # R
    rgba[..., 3] = 255  # A
    rgba_path = tmp_path / "rgba_odd.png"
    assert cv2.imwrite(str(rgba_path), rgba)

    frames, _, info = sample_frames(rgba_path, max_width=None)
    assert frames.shape == (1, 31, 45, 3)
    assert info.pix_fmt == "rgba32"

    # Odd-sized frames exported to H.264 MP4 succeed cleanly
    odd_frames = np.full((3, 31, 45, 3), 0.3, dtype=np.float32)
    out_mp4 = tmp_path / "odd.mp4"
    export_frames_as_video(odd_frames, out_mp4, fps=12.0)
    assert out_mp4.exists() and out_mp4.stat().st_size > 0

    # Cube filename with apostrophe works with ffmpeg lut3d
    apostrophe_cube = tmp_path / "user's_lut.cube"
    save_cube(apostrophe_cube, _identity_table(5))
    graded_png = tmp_path / "graded_quote.png"
    grade_video_with_ffmpeg(rgba_path, apostrophe_cube, graded_png)
    assert graded_png.exists() and graded_png.stat().st_size > 0


def test_mcp_remaining_tools_and_web_security(tmp_path, monkeypatch):
    # Create a tiny test PNG
    img = np.full((32, 32, 3), 120, dtype=np.uint8)
    img[:, :16, 1] = 200  # some green pixels
    img_path = tmp_path / "sample.png"
    assert cv2.imwrite(str(img_path), img)

    # MCP trace_lut, edit_lut_color_balance, extract_frame, preview_lut_on_footage
    cube_out = tmp_path / "traced.cube"
    tr = trace_lut(str(img_path), str(cube_out), num_frames=1, max_width=32, use_sprinkles=False)
    assert tr["mode"] == "algo_only"
    assert cube_out.exists()

    bal_out = tmp_path / "bal.cube"
    bal = edit_lut_color_balance(str(cube_out), str(bal_out), zone="midtones", g_shift=0.05)
    assert bal["size"] == 33

    ext_png = tmp_path / "ext.png"
    ext = extract_frame(str(img_path), str(ext_png), frame_index=0, max_width=32)
    assert Path(ext["image_path"]).exists()

    with pytest.raises(ValueError, match="frame_index"):
        preview_lut_on_footage(str(cube_out), str(img_path), str(tmp_path / "x.png"), frame_index=-1)

    # Web API: image job with export_log=True outputs .png (not crashing .mp4!) + invalid job_id / profile rejected
    monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
    client = TestClient(web_app.app)

    assert client.get("/api/jobs/not-valid!!").status_code == 400
    assert client.get("/api/jobs/../../etc/passwd/preview/graded").status_code in (400, 404)

    with img_path.open("rb") as fh:
        bad_prof = client.post(
            "/api/jobs",
            files={"file": ("sample.png", fh, "image/png")},
            data={"profile": "unsupported_cam"},
        )
    assert bad_prof.status_code == 400

    with img_path.open("rb") as fh:
        ok_resp = client.post(
            "/api/jobs",
            files={"file": ("sample.png", fh, "image/png")},
            data={"profile": "apple_log_2", "mode": "algo_only", "num_frames": "1", "export_log": "true"},
        )
    assert ok_resp.status_code == 200
    job_id = ok_resp.json()["job_id"]
    jr = client.get(f"/api/jobs/{job_id}").json()
    assert jr["status"] == "done"
    assert jr["log_video_path"].endswith(".png")
    log_dl = client.get(f"/api/jobs/{job_id}/log-video")
    assert log_dl.status_code == 200
    assert log_dl.headers["content-type"] == "image/png"

    # Invalid RAW name rejected cleanly
    bad_raw = client.post(f"/api/jobs/{job_id}/test-raw", data={"raw_name": "../pyproject.toml"})
    assert bad_raw.status_code == 404
