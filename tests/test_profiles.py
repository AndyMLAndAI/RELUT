"""Unit tests for color science profiles and .cube LUT I/O."""

import numpy as np
from relut.color.cube_io import load_cube, save_cube
from relut.color.profiles import (
    AppleLog2Profile,
    delta_e_2000,
    get_log_profile,
    linear_to_rec709_oetf,
    rec709_eotf_to_linear,
)


def test_apple_log_2_curve_invertibility():
    prof = get_log_profile("apple_log_2")
    assert isinstance(prof, AppleLog2Profile)
    p = np.linspace(0.0, 1.0, 500)
    lin = prof.log_to_linear(p)
    p_rt = prof.linear_to_log(lin)
    assert np.max(np.abs(p - p_rt)) < 1e-6


def test_canonical_rec709_round_trip():
    prof = AppleLog2Profile()
    rng = np.random.default_rng(7)
    # Valid in-Rec.709 colors in [0, 1]
    y = rng.uniform(0.0, 0.99, size=(200, 3))
    log_est = prof.from_canonical_rec709(y, shoulder_knee=0.90)
    y_rt = prof.to_canonical_rec709(log_est, shoulder_knee=0.90)
    assert np.mean(np.abs(y - y_rt)) < 1e-4


def test_rec709_oetf_eotf_round_trip():
    x = np.linspace(0.0, 1.0, 1000)
    assert np.max(np.abs(rec709_eotf_to_linear(linear_to_rec709_oetf(x)) - x)) < 1e-3


def test_cube_save_load_roundtrip(tmp_path):
    g = np.linspace(0.0, 1.0, 17, dtype=np.float32)
    bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")
    table = np.stack([rr, gg, bb], axis=-1)
    cube_path = tmp_path / "identity.cube"
    save_cube(cube_path, table, title="Test Identity")
    loaded = load_cube(cube_path)
    assert loaded.size == 17
    assert loaded.title == "Test Identity"
    assert np.max(np.abs(loaded.table - table)) < 1e-5


def test_delta_e_2000_zero_for_identical():
    rng = np.random.default_rng(1)
    rgb = rng.uniform(0, 1, size=(50, 3))
    de = delta_e_2000(rgb, rgb)
    assert np.max(de) < 1e-6
