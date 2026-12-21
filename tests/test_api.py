"""Integration tests for FastAPI backend endpoints."""

from pathlib import Path
import time
import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from relut.color.cube_io import apply_lut_tetrahedral, load_cube
from relut.video.io import sample_frames
import relut.web.app as web_app
from relut.web.app import app

WORKSPACE = Path(__file__).resolve().parents[1]


def test_web_api_profiles_and_image_job(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
    client = TestClient(app)
    resp = client.get("/api/profiles")
    assert resp.status_code == 200
    data = resp.json()
    assert any(p["name"] == "apple_log_2" and p["supported"] for p in data["profiles"])

    # Create graded test image from RAW + LUT
    raw_path = WORKSPACE / "RAW" / "VP_18Pro_4K60P_AppleLog2_01.mov"
    lut_path = WORKSPACE / "LUTs" / "High_Contrast__Apple_Log_2_.cube"
    if not raw_path.exists() or not lut_path.exists():
        pytest.skip("Local RAW/LUT sample files not present")
    raw, _, _ = sample_frames(raw_path, num_frames=1, max_width=240)
    lut = load_cube(lut_path)
    y = apply_lut_tetrahedral(lut, raw[0])
    img_path = tmp_path / "graded_test.png"
    cv2.imwrite(str(img_path), np.round(y[..., ::-1] * 255).astype(np.uint8))

    with img_path.open("rb") as fh:
        post_resp = client.post(
            "/api/jobs",
            files={"file": ("graded_test.png", fh, "image/png")},
            data={"profile": "apple_log_2", "mode": "algo_only", "num_frames": "1", "export_log": "false"},
        )
    assert post_resp.status_code == 200
    job_id = post_resp.json()["job_id"]

    # Poll until complete
    for _ in range(30):
        jr = client.get(f"/api/jobs/{job_id}").json()
        if jr["status"] in {"done", "error"}:
            break
        time.sleep(0.1)

    assert jr["status"] == "done"
    assert jr["result"]["roundtrip"]["accuracy_pct"] > 95.0
    cube_dl = client.get(f"/api/jobs/{job_id}/cube")
    assert cube_dl.status_code == 200
    assert "LUT_3D_SIZE 33" in cube_dl.text
