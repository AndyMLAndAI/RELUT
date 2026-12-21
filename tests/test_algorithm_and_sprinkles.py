"""Tests for Stage 1 AlgorithmicDegrader and AI Sprinkles module."""

from pathlib import Path
import numpy as np
import pytest
import torch
from relut.color.cube_io import apply_lut_tetrahedral, load_cube
from relut.metrics import evaluate_frames
from relut.stage1.algorithm import AlgorithmicDegrader
from relut.stage1.sprinkles import BlindLogReconstructor, Stage1SprinklesModule, prepare_sprinkle_inputs
from relut.video.io import sample_frames

WORKSPACE = Path(__file__).resolve().parents[1]


def test_algorithmic_degrader_runs_cleanly():
    raw_path = WORKSPACE / "RAW" / "VP_18Pro_4K60P_AppleLog2_01.mov"
    lut_path = WORKSPACE / "LUTs" / "Warm_Golden_Hour__Apple_Log_2_.cube"
    if not raw_path.exists() or not lut_path.exists():
        pytest.skip("Local RAW/LUT sample files not present")
    raw, _, _ = sample_frames(raw_path, num_frames=2, max_width=240)
    lut = load_cube(lut_path)
    y = apply_lut_tetrahedral(lut, raw)
    algo = AlgorithmicDegrader()
    x_hat, params = algo.reconstruct_log(y)
    assert x_hat.shape == raw.shape
    assert np.all((x_hat >= 0.0) & (x_hat <= 1.0))
    assert evaluate_frames(x_hat, raw).accuracy_pct > 94.0
    assert not params.is_monochrome


def test_sprinkles_zero_init_preserves_algorithm_exactness():
    raw_path = WORKSPACE / "RAW" / "VP_18Pro_4K60P_AppleLog2_01.mov"
    lut_path = WORKSPACE / "LUTs" / "Cool_Blue_Steel__Apple_Log_2_.cube"
    if not raw_path.exists() or not lut_path.exists():
        pytest.skip("Local RAW/LUT sample files not present")
    raw, _, _ = sample_frames(raw_path, num_frames=2, max_width=192)
    lut = load_cube(lut_path)
    y = apply_lut_tetrahedral(lut, raw)

    algo_only = BlindLogReconstructor(use_sprinkles=False)
    x_algo, _, _, _ = algo_only.reconstruct(y)

    mod = Stage1SprinklesModule()
    _, _, _, params = algo_only.reconstruct(y)
    lut_feats = prepare_sprinkle_inputs(y, params)
    with torch.no_grad():
        x_hat, x_glob, rel, _, _ = mod(
            torch.from_numpy(y).unsqueeze(0),
            torch.from_numpy(x_algo).unsqueeze(0),
            lut_feats,
        )
    assert np.max(np.abs(x_glob.squeeze(0).numpy() - x_algo)) < 1e-5
    assert np.max(np.abs(x_hat.squeeze(0).numpy() - x_algo)) < 1e-5
    assert rel.min().item() >= 0.05 and rel.max().item() <= 1.0
