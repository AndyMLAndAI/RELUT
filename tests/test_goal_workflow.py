"""End-to-end tests for Apple Log/Rec.709 profiles, setup helper, 17-tool MCP server, polish loop, and docs."""

from __future__ import annotations

import json
from pathlib import Path
import re
import cv2
import numpy as np
import pytest

from relut.color.cube_io import apply_lut_tetrahedral, load_cube, save_cube
from relut.color.lut_polish import (
    diagnose_lut_cohesion,
    harmonize_lut_family,
    smooth_lut_3d,
)
from relut.color.profiles import (
    AppleLogProfile,
    Rec709Profile,
    get_log_profile,
)
from relut.mcp_server import (
    analyze_footage_colors,
    clean_lut_neutrals,
    compare_lut_iterations,
    diagnose_lut,
    edit_lut_hue_region,
    evaluate_lut_iteration,
    find_niche_color_frames,
    harmonize_lut,
    list_supported_profiles,
    preview_lut_on_footage,
    relut_lut_extraction_prompt,
    render_lut_comparison,
    resource_profiles,
    smooth_lut,
    trace_lut_batch,
)
from relut.setup_helper import run_setup
from relut.video.io import export_frames_as_video

WORKSPACE = Path(__file__).resolve().parents[1]


def _identity_table(size: int = 17) -> np.ndarray:
    g = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([rr, gg, bb], axis=-1)


def test_apple_log_and_rec709_profiles_and_aliases():
    p1 = get_log_profile("Apple Log")
    assert isinstance(p1, AppleLogProfile)
    assert get_log_profile("apple-log-2").name == "apple_log_2"
    assert get_log_profile("Rec.709").name == "rec709"
    assert get_log_profile("bt709").name == "rec709"
    assert get_log_profile("srgb").name == "rec709"

    # Apple Log curve invertibility
    x = np.linspace(0.0, 1.0, 200)
    assert np.max(np.abs(p1.linear_to_log(p1.log_to_linear(x)) - x)) < 1e-6

    # Rec.709 canonical transform is exact identity
    p709 = Rec709Profile()
    rng = np.random.default_rng(0)
    rgb = rng.uniform(0.0, 1.0, size=(50, 3))
    assert np.max(np.abs(p709.to_canonical_rec709(rgb) - rgb)) < 1e-9
    assert np.max(np.abs(p709.from_canonical_rec709(rgb) - rgb)) < 1e-9


def test_setup_helper_merges_config_and_installs_skill(tmp_path):
    mcp_cfg = tmp_path / "client" / "mcp_config.json"
    mcp_cfg.parent.mkdir(parents=True, exist_ok=True)
    mcp_cfg.write_text(
        json.dumps({"mcpServers": {"other_server": {"command": "node", "args": ["foo.js"]}}}),
        encoding="utf-8",
    )
    skill_dest = tmp_path / "skills" / "relut"

    res = run_setup(
        repo_root=WORKSPACE,
        install_deps=False,
        configure_mcp=True,
        install_skills=True,
        extra_mcp_config=mcp_cfg,
        extra_skill_dir=skill_dest,
    )
    assert res["mcp_import_ok"] is True
    assert res["ffmpeg"] is not None
    assert res["ffprobe"] is not None

    merged = json.loads(mcp_cfg.read_text(encoding="utf-8"))
    assert "other_server" in merged["mcpServers"]
    assert "relut" in merged["mcpServers"]
    assert merged["mcpServers"]["relut"]["args"] == ["-m", "relut.mcp_server"]
    assert mcp_cfg.with_suffix(".json.bak").exists()

    assert (skill_dest / "SKILL.md").exists()
    assert (skill_dest / "references" / "color_family_guide.md").exists()


def test_full_mcp_polish_and_reiteration_loop(tmp_path):
    # 1. Create two tiny synthetic videos: one mixed color, one containing a niche green frame
    rng = np.random.default_rng(7)
    warm_frames = np.zeros((4, 64, 96, 3), dtype=np.float32)
    warm_frames[..., 0] = np.linspace(0.15, 0.85, 96)[None, None, :]
    warm_frames[..., 1] = np.linspace(0.10, 0.60, 64)[None, :, None]
    warm_frames[..., 2] = 0.25
    # Put a crisp green patch ONLY in frame index 2
    green_vid = warm_frames.copy()
    green_vid[2, 16:48, 24:72, :] = np.array([0.12, 0.78, 0.20], dtype=np.float32)

    vid1 = tmp_path / "clip1.mp4"
    vid2 = tmp_path / "clip2.mp4"
    export_frames_as_video(warm_frames, vid1, fps=24.0)
    export_frames_as_video(green_vid, vid2, fps=24.0)

    # 2. Also create a different-aspect image to verify mixed-size batch pooling
    img3 = np.clip(rng.uniform(0.1, 0.9, size=(80, 64, 3)), 0.0, 1.0).astype(np.float32)
    img_path = tmp_path / "still3.png"
    assert cv2.imwrite(str(img_path), np.round(img3[..., ::-1] * 255.0).astype(np.uint8))

    # 3. Profile discovery + resource + prompt
    profs = list_supported_profiles()
    supported_names = {p["name"] for p in profs["supported"]}
    assert {"apple_log_2", "apple_log", "rec709"}.issubset(supported_names)
    assert "apple_log" in resource_profiles()
    assert "start_lut_session" in relut_lut_extraction_prompt("rec709")
    assert "auto_polish_lut" in relut_lut_extraction_prompt("rec709")

    # 4. Phase 1: Analyze footage hues
    cov = analyze_footage_colors([str(vid1), str(vid2)], num_frames_per_clip=4, max_width=96)
    assert cov["total_pixels_analyzed"] > 0
    assert "sectors" in cov and len(cov["sectors"]) == 12

    # 5. Phase 2: Multi-clip extraction (Rec.709 profile + mixed size still)
    base_cube = tmp_path / "00_base.cube"
    tr = trace_lut_batch(
        graded_paths=[str(vid1), str(vid2), str(img_path)],
        out_cube_path=str(base_cube),
        profile="rec709",
        frames_per_clip=4,
        max_width=96,
        use_sprinkles=False,
        title="Test Multi-Clip Look",
    )
    assert tr["clips_pooled"] == 3
    assert base_cube.exists()
    assert tr["roundtrip"]["accuracy_pct"] > 90.0

    # 6. Phase 3: Diagnose LUT health & cohesion
    diag0 = diagnose_lut(str(base_cube), footage_paths=[str(vid1), str(vid2)], num_frames_per_clip=4)
    assert 0.0 <= diag0["cohesion_score"] <= 100.0
    assert "neutral_axis" in diag0 and "smoothness" in diag0

    # 7. Phase 4: Find exact frame with niche green color
    found = find_niche_color_frames(str(vid2), target_hue_deg=120.0, max_scan_frames=4, top_k=2)
    assert found["best_frames"][0]["frame_index"] == 2
    assert found["best_frames"][0]["pixel_pct"] > 10.0

    # Render side-by-side comparison sheet with green contour overlay
    comp1 = tmp_path / "comp_niche.png"
    cs1 = render_lut_comparison(
        graded_path=str(vid2),
        cube_path=str(base_cube),
        out_image_path=str(comp1),
        frame_index=2,
        profile="rec709",
        target_hue_deg=120.0,
        max_width=96,
    )
    assert comp1.exists() and cs1["panel_count"] == 3
    assert cs1["niche_hue_stats"]["graded_pixel_pct"] > 10.0

    # Surgical hue edit + preview with target_hue_deg stats
    iter1 = tmp_path / "01_niche_fix.cube"
    edit_lut_hue_region(str(base_cube), str(iter1), target_hue_deg=120.0, hue_shift_deg=-6.0, sat_scale=1.10)
    prev = preview_lut_on_footage(str(iter1), str(vid2), str(tmp_path / "prev_green.png"), frame_index=2, target_hue_deg=120.0, max_width=96)
    assert prev["target_pixel_pct"] > 0.0

    # 8. Phase 5: Harmonize, clean neutrals, smooth
    iter2 = tmp_path / "02_harmonized.cube"
    diag2 = harmonize_lut(str(iter1), str(iter2), strength=0.55, protect_skin=True, smooth_strength=0.15)
    assert 0.0 <= diag2["cohesion_score"] <= 100.0

    iter3 = tmp_path / "03_clean.cube"
    clean_lut_neutrals(str(iter2), str(iter3), strength=0.45, shadows_preserve=0.6, highlights_preserve=0.6)

    iter4 = tmp_path / "04_smooth.cube"
    diag4 = smooth_lut(str(iter3), str(iter4), sigma=0.55, blend=0.4, preserve_endpoints=True)
    assert iter4.exists() and "cohesion_score" in diag4

    # 9. Phase 6: Compare + Evaluate + 4-panel diff heatmap sheet
    cmp = compare_lut_iterations(str(base_cube), str(iter4))
    assert "delta_e_2000_mean" in cmp and "cohesion_delta" in cmp

    ev = evaluate_lut_iteration(str(iter4), [str(vid1), str(vid2)], profile="rec709", num_frames_per_clip=4, max_width=96)
    assert 0.0 <= ev["composite_score"] <= 100.0

    comp2 = tmp_path / "comp_diff.png"
    cs2 = render_lut_comparison(
        graded_path=str(vid2),
        cube_path=str(iter4),
        out_image_path=str(comp2),
        frame_index=2,
        profile="rec709",
        prev_cube_path=str(base_cube),
        max_width=96,
    )
    assert comp2.exists() and cs2["panel_count"] == 4


def test_harmonize_pulls_outlier_sector_and_smooth_preserves_endpoints(tmp_path):
    # Construct an identity LUT with an intentionally garish magenta outlier sector
    from relut.color.lut_edit import _rgb_to_hsv
    tbl = _identity_table(17)
    in_h, in_s, _ = _rgb_to_hsv(tbl)
    d_mag = np.abs(((in_h - 300.0 + 180.0) % 360.0) - 180.0)
    magenta_mask = (d_mag < 18.0) & (in_s > 0.20)
    tbl[magenta_mask] = np.clip(tbl[magenta_mask] + np.array([0.0, 0.35, -0.35]), 0.0, 1.0)
    # Set custom endpoints to verify smoothing preserves exact black/white anchors
    tbl[0, 0, 0] = [0.02, 0.02, 0.02]
    tbl[-1, -1, -1] = [0.98, 0.98, 0.98]

    src = tmp_path / "outlier.cube"
    save_cube(src, tbl)
    before = diagnose_lut_cohesion(src)
    assert before["sectors"]["magentas"]["family_outlier_score"] > 1.0

    harm = tmp_path / "harm.cube"
    harmonize_lut_family(src, harm, strength=0.85, protect_skin=True, smooth_strength=0.30)
    after = diagnose_lut_cohesion(harm)
    assert after["sectors"]["magentas"]["family_outlier_score"] < before["sectors"]["magentas"]["family_outlier_score"]
    assert after["cohesion_score"] > before["cohesion_score"]

    sm = tmp_path / "sm.cube"
    sm_lut = smooth_lut_3d(harm, sm, sigma=0.7, blend=0.5, preserve_endpoints=True)
    after_sm = diagnose_lut_cohesion(sm)
    assert after_sm["smoothness"]["laplacian_p99"] < after["smoothness"]["laplacian_p99"]
    assert np.allclose(sm_lut.table[0, 0, 0], [0.02, 0.02, 0.02], atol=1e-5)
    assert np.allclose(sm_lut.table[-1, -1, -1], [0.98, 0.98, 0.98], atol=1e-5)


def test_session_workflow_end_to_end(tmp_path, monkeypatch):
    import relut.session as sess_mod
    from relut.mcp_server import (
        apply_session_edit,
        auto_polish_lut,
        finalize_lut,
        get_session_history,
        measure_niche_color_error,
        render_qa_sheet,
        rollback_session,
        start_lut_session,
        view_preview_image,
        extract_and_diagnose,
    )
    from mcp.server.mcpserver import Image as McpImage

    monkeypatch.setattr(sess_mod, "SESSIONS_ROOT", tmp_path / "sessions")

    # Build two synthetic clips where frame 2 of clip2 has a distinct niche green patch
    warm = np.zeros((4, 64, 96, 3), dtype=np.float32)
    warm[..., 0] = np.linspace(0.2, 0.85, 96)[None, None, :]
    warm[..., 1] = np.linspace(0.15, 0.65, 64)[None, :, None]
    warm[..., 2] = 0.25
    with_green = warm.copy()
    with_green[2, 16:48, 24:72, :] = np.array([0.10, 0.80, 0.22], dtype=np.float32)

    vid1 = tmp_path / "shot1.mp4"
    vid2 = tmp_path / "shot2.mp4"
    export_frames_as_video(warm, vid1, fps=24.0)
    export_frames_as_video(with_green, vid2, fps=24.0)

    # 1. Start session with custom work_dir and verify loading by session_id works
    custom_dir = tmp_path / "custom_work"
    started = start_lut_session(
        footage_paths=[str(vid1), str(vid2)],
        profile="rec709",
        look_name="Session Test Look",
        work_dir=str(custom_dir),
    )
    sid = started["session_id"]
    assert started["next_action"]["tool"] == "extract_and_diagnose"
    assert Path(started["session_dir"]) == custom_dir.resolve()

    # 2. Extract + cache + diagnose + hunt niche frames
    ex = extract_and_diagnose(sid, frames_per_clip=4, max_width=96, use_sprinkles=False, max_samples=10_000, irls_iters=2)
    assert ex["version"] == "v0_base"
    assert (Path(started["session_dir"]) / "cache.npz").exists()
    assert "greens" in ex["niche_frames"]
    assert ex["scores"]["roundtrip_acc_pct"] > 90.0
    assert ex["next_actions"]

    # 3. Measure niche green error (exact HSV + suggested_edit)
    meas = measure_niche_color_error(sid, target_hue_deg=120.0)
    assert meas["verdict"] in ("MATCHED", "ADJUST")
    assert meas["pixel_pct"] > 10.0

    # 4. Destructive edit gets automatically REVERTed by the KEEP/REVERT gate
    bad_edit = apply_session_edit(
        sid,
        edit="color_balance",
        label="bad_test",
        zone="all",
        r_shift=0.25,
        g_shift=-0.25,
        auto_keep_gate=True,
    )
    assert bad_edit["verdict"] == "REVERT"
    assert bad_edit["current_version"] == "v0_base"

    # 5. Auto-polish pass runs cleanly
    pol = auto_polish_lut(sid, strength="gentle", protect_skin=True)
    assert pol["verdict"] in ("KEEP", "CLEAN", "REVERT")

    # 6. History & rollback
    hist = get_session_history(sid)
    assert len(hist["versions"]) >= 2
    rb = rollback_session(sid, version="best")
    assert rb["current_version"] == hist["best_version"]

    # 7. Multi-row QA sheet + inline vision Image
    qa = render_qa_sheet(sid, compare_to="base", panel_width=180, max_rows=3)
    qa_path = Path(qa["contact_sheet_path"])
    assert qa_path.exists()
    assert len(qa["rows"]) >= 2
    img_obj = view_preview_image(str(qa_path))
    assert isinstance(img_obj, McpImage)

    # 8. Finalize exports .cube + .report.json + final QA sheet
    fin = finalize_lut(sid, title="Final Session Test LUT")
    assert Path(fin["final_cube_path"]).exists()
    assert Path(fin["final_cube_path"]).with_suffix(".report.json").exists()
    assert Path(fin["qa_contact_sheet"]).exists()


def test_repo_docs_and_mcp_tool_names_stay_in_sync():
    init_prompt = WORKSPACE / "init_prompt.md"
    readme = WORKSPACE / "README.md"
    skill_md = WORKSPACE / "skills" / "relut" / "SKILL.md"
    guide_md = WORKSPACE / "skills" / "relut" / "references" / "color_family_guide.md"
    example_md = WORKSPACE / "skills" / "relut" / "references" / "worked_example.md"
    setup_py = WORKSPACE / "scripts" / "setup_relut.py"
    gitignore = WORKSPACE / ".gitignore"

    for p in (init_prompt, readme, skill_md, guide_md, example_md, setup_py, gitignore):
        assert p.exists() and p.stat().st_size > 50, f"Missing or empty: {p}"

    import anyio
    import relut.mcp_server as srv
    assert srv.mcp.instructions and "start_lut_session" in srv.mcp.instructions

    async def _list_names():
        tools = await srv.mcp.list_tools()
        return {t.name for t in tools}

    registered = anyio.run(_list_names)
    expected_primary = {
        "list_supported_profiles",
        "start_lut_session",
        "extract_and_diagnose",
        "measure_niche_color_error",
        "apply_session_edit",
        "auto_polish_lut",
        "rollback_session",
        "get_session_history",
        "render_qa_sheet",
        "view_preview_image",
        "finalize_lut",
        "inspect_lut",
        "diagnose_lut",
        "extract_frame",
    }
    assert expected_primary == registered

    skill_text = skill_md.read_text(encoding="utf-8")
    init_text = init_prompt.read_text(encoding="utf-8")
    for ref in (
        "start_lut_session",
        "extract_and_diagnose",
        "measure_niche_color_error",
        "apply_session_edit",
        "auto_polish_lut",
        "render_qa_sheet",
        "view_preview_image",
        "finalize_lut",
    ):
        assert ref in skill_text
        assert ref in init_text
