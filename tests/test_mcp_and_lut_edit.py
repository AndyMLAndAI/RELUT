"""Tests for LUT hue-region editing and RELUT MCP server tools."""

from pathlib import Path
import pytest
from relut.color.lut_edit import edit_color_balance, edit_hue_region, inspect_lut_summary
from relut.mcp_server import edit_lut_hue_region, inspect_lut, preview_lut_on_footage

WORKSPACE = Path(__file__).resolve().parents[1]


def test_edit_hue_region_and_balance(tmp_path):
    src_cube = WORKSPACE / "LUTs" / "Warm_Golden_Hour__Apple_Log_2_.cube"
    if not src_cube.exists():
        pytest.skip("Local LUT sample file not present")
    out_cube = tmp_path / "greens_edited.cube"
    before = inspect_lut_summary(src_cube)
    edit_hue_region(src_cube, out_cube, target_hue_deg=120.0, hue_shift_deg=-15.0, sat_scale=1.25)
    after = inspect_lut_summary(out_cube)
    assert after["size"] == 33
    assert after["hue_sectors"]["greens"]["mean_sat"] >= before["hue_sectors"]["greens"]["mean_sat"]

    out_bal = tmp_path / "bal.cube"
    edit_color_balance(out_cube, out_bal, zone="shadows", b_shift=0.02)
    assert out_bal.exists()


def test_mcp_tools_end_to_end(tmp_path):
    src_cube = WORKSPACE / "LUTs" / "Bright___Airy__Apple_Log_2_.cube"
    raw_mov = WORKSPACE / "RAW" / "VP_18Pro_4K60P_AppleLog2_04.mov"
    if not src_cube.exists() or not raw_mov.exists():
        pytest.skip("Local RAW/LUT sample files not present")
    edited_cube = tmp_path / "mcp_edited.cube"
    res = edit_lut_hue_region(str(src_cube), str(edited_cube), target_hue_deg=120.0, hue_shift_deg=10.0)
    assert res["size"] == 33
    assert inspect_lut(str(edited_cube))["size"] == 33

    preview_png = tmp_path / "preview.png"
    prev = preview_lut_on_footage(str(edited_cube), str(raw_mov), str(preview_png), frame_index=10, max_width=320)
    assert Path(prev["preview_image"]).exists()
    assert "green_pixel_pct" in prev
