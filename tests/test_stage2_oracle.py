"""Tests verifying Stage 2 sparse tetrahedral LUT solver on oracle RAW + graded pairs."""

from pathlib import Path
import numpy as np
import pytest
from relut.color.cube_io import apply_lut_tetrahedral, load_cube
from relut.metrics import evaluate_frames
from relut.stage2.solver import TetrahedralLUTSolver
from relut.video.io import sample_frames

WORKSPACE = Path(__file__).resolve().parents[1]


def test_stage2_oracle_unseen_clip_accuracy():
    raw1 = WORKSPACE / "RAW" / "VP_18Pro_4K60P_AppleLog2_01.mov"
    raw2 = WORKSPACE / "RAW" / "VP_18Pro_4K60P_AppleLog2_02.mov"
    lut_path = WORKSPACE / "LUTs" / "Cinematic_Teal___Orange__Apple_Log_2_.cube"
    if not raw1.exists() or not raw2.exists() or not lut_path.exists():
        pytest.skip("Local RAW/LUT sample files not present")
    raw_train, _, _ = sample_frames(raw1, num_frames=4, max_width=240)
    raw_test, _, _ = sample_frames(raw2, num_frames=2, max_width=240)
    lut_gt = load_cube(lut_path)

    y_train = apply_lut_tetrahedral(lut_gt, raw_train)
    y_test_gt = apply_lut_tetrahedral(lut_gt, raw_test)

    solver = TetrahedralLUTSolver(max_samples=40_000, irls_iters=3)
    res = solver.solve(raw_train, y_train)
    y_test_pred = apply_lut_tetrahedral(res.table, raw_test)

    report = evaluate_frames(y_test_pred, y_test_gt)
    assert report.accuracy_pct >= 98.0
    assert res.gamut_coverage_pct > 0.1
