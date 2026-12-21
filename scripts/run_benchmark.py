"""Comprehensive accuracy & ablation benchmark for RELUT (Algo Only vs Algo + AI Sprinkles)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import numpy as np
from relut.color.cube_io import apply_lut_tetrahedral, load_cube
from relut.metrics import evaluate_frames
from relut.pipeline import DEFAULT_CKPT, RelutPipeline
from relut.video.io import probe_video, sample_frames


def _compress_420_h264(frames: np.ndarray, tmp_mp4: Path, fps: float = 24.0, crf: int = 22) -> np.ndarray:
    """Round-trip frames through H.264 4:2:0 yuv420p encoding to simulate YouTube compression."""
    n, h, w, _ = frames.shape
    u8 = np.round(np.clip(frames, 0.0, 1.0) * 255.0).astype(np.uint8)
    tmp_mp4.parent.mkdir(parents=True, exist_ok=True)
    vf_args = ["-vf", "scale='trunc(iw/2)*2':'trunc(ih/2)*2'"] if (w % 2 != 0 or h % 2 != 0) else []
    cmd_enc = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.2f}",
        "-i", "-", *vf_args, "-c:v", "libx264", "-crf", str(crf), "-preset", "fast",
        "-pix_fmt", "yuv420p", str(tmp_mp4),
    ]
    subprocess.run(cmd_enc, input=u8.tobytes(), check=True)
    decoded, _, _ = sample_frames(tmp_mp4, num_frames=n, max_width=w, bit_depth=8, frame_indices=list(range(n)))
    return decoded


def run_paired_benchmark(
    raw_dir: Path = Path("RAW"),
    luts_dir: Path = Path("LUTs"),
    out_dir: Path = Path("benchmark/results"),
    ckpt_path: Path = DEFAULT_CKPT,
    val_clip_names: tuple[str, ...] = (
        "VP_18Pro_4K60P_AppleLog2_02.mov",
        "VP_18Pro_4K60P_AppleLog2_03.mov",
    ),
) -> dict:
    """Evaluate Stage 1 (Log Acc) & Stage 2 (LUT Acc on unseen GT RAW) across held-out clips & LUTs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    val_clips = []
    for name in val_clip_names:
        p = raw_dir / name
        if p.exists():
            fr, _, info = sample_frames(p, num_frames=8, max_width=320, bit_depth=16)
            val_clips.append((name, fr, info))

    lut_paths = sorted(luts_dir.glob("*.cube"))
    pipe_algo = RelutPipeline("apple_log_2", checkpoint_path=None, use_sprinkles=False)
    pipe_ai = RelutPipeline("apple_log_2", checkpoint_path=ckpt_path, use_sprinkles=True)

    results_clean: list[dict] = []
    results_comp: list[dict] = []

    for lp in lut_paths:
        lut_gt = load_cube(lp)
        is_bw = ("B_W" in lp.stem) or ("B&W" in lp.stem)

        for cond_name, use_comp, target_list in [("clean", False, results_clean), ("h264_crf22", True, results_comp)]:
            s1_algo, s1_ai = [], []
            s2_algo, s2_ai = [], []
            de_ai = []

            for clip_idx, (cname, x_gt, info) in enumerate(val_clips):
                # Split clip: fit LUT on first 5 frames, verify Stage 2 on held-out 3 frames of the clip
                x_fit = x_gt[:5]
                x_eval = x_gt[5:]
                y_fit_clean = apply_lut_tetrahedral(lut_gt, x_fit)
                y_eval_gt = apply_lut_tetrahedral(lut_gt, x_eval)

                if use_comp:
                    y_fit = _compress_420_h264(y_fit_clean, out_dir / "_tmp_comp" / f"{lp.stem}_{clip_idx}.mp4")
                else:
                    y_fit = y_fit_clean

                for mode_pipe, s1_list, s2_list, de_list in [
                    (pipe_algo, s1_algo, s2_algo, None),
                    (pipe_ai, s1_ai, s2_ai, de_ai),
                ]:
                    res = mode_pipe.trace_from_frames(
                        y_fit,
                        out_dir / "paired_cubes" / f"{lp.stem}_{cname}_{clip_idx}.cube",
                        info,
                        holdout_val_split=False,
                    )
                    # Stage 1 Log Reconstruction Accuracy vs Ground-Truth RAW Log
                    r1 = evaluate_frames(res.reconstructed_log_frames, x_fit)
                    s1_list.append(r1.accuracy_pct)

                    # Stage 2 LUT Retracing Accuracy: apply recovered LUT onto UNSEEN GT RAW frames
                    y_pred_on_gt = apply_lut_tetrahedral(res.lut_table, x_eval)
                    r2 = evaluate_frames(y_pred_on_gt, y_eval_gt, compute_de2000=(de_list is not None))
                    s2_list.append(r2.accuracy_pct)
                    if de_list is not None and r2.delta_e_2000_mean is not None:
                        de_list.append(r2.delta_e_2000_mean)

            row = {
                "lut": lp.stem,
                "is_bw": is_bw,
                "condition": cond_name,
                "stage1_algo_acc": round(float(np.mean(s1_algo)), 2),
                "stage1_ai_acc": round(float(np.mean(s1_ai)), 2),
                "stage2_algo_acc": round(float(np.mean(s2_algo)), 2),
                "stage2_ai_acc": round(float(np.mean(s2_ai)), 2),
                "stage2_ai_deltaE2000": round(float(np.mean(de_ai)), 2) if de_ai else None,
            }
            target_list.append(row)
            print(
                f"[{cond_name:10s}] {lp.stem:42s} | "
                f"S1: {row['stage1_algo_acc']:5.2f}% -> {row['stage1_ai_acc']:5.2f}% | "
                f"S2: {row['stage2_algo_acc']:5.2f}% -> {row['stage2_ai_acc']:5.2f}% (dE={row['stage2_ai_deltaE2000']})"
            )

    def _agg(rows: list[dict], chroma_only: bool = False) -> dict:
        sub = [r for r in rows if not (chroma_only and r["is_bw"])]
        if not sub:
            return {
                "stage1_algo_mean": None,
                "stage1_ai_mean": None,
                "stage2_algo_mean": None,
                "stage2_ai_mean": None,
            }
        return {
            "stage1_algo_mean": round(float(np.mean([r["stage1_algo_acc"] for r in sub])), 2),
            "stage1_ai_mean": round(float(np.mean([r["stage1_ai_acc"] for r in sub])), 2),
            "stage2_algo_mean": round(float(np.mean([r["stage2_algo_acc"] for r in sub])), 2),
            "stage2_ai_mean": round(float(np.mean([r["stage2_ai_acc"] for r in sub])), 2),
        }

    return {
        "clean_all": _agg(results_clean),
        "clean_chromatic": _agg(results_clean, chroma_only=True),
        "compressed_all": _agg(results_comp),
        "compressed_chromatic": _agg(results_comp, chroma_only=True),
        "per_lut_clean": results_clean,
        "per_lut_compressed": results_comp,
    }


def run_youtube_benchmark(
    benchmark_dir: Path = Path("benchmark"),
    raw_ref: Path = Path("RAW/VP_18Pro_4K60P_AppleLog2_01.mov"),
    out_dir: Path = Path("benchmark/results"),
    ckpt_path: Path = DEFAULT_CKPT,
    num_frames: int = 64,
    max_width: int = 960,
    max_samples: int = 250_000,
    irls_iters: int = 5,
) -> list[dict]:
    """Run MAXed-out RELUT LUT extraction on downloaded max-res YouTube benchmark clips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    yt_files = sorted(
        p for p in benchmark_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"} and not p.name.startswith("_tmp")
    )
    use_ai = ckpt_path.exists()
    pipe_max = RelutPipeline("apple_log_2", checkpoint_path=ckpt_path if use_ai else None, use_sprinkles=use_ai)
    pipe_max.solver.max_samples = max_samples
    pipe_max.solver.irls_iters = irls_iters

    name_map = {
        "yt_lCjDBgoDIlc_dc_from10s": (
            "Washington_DC__Apple_Log_2_.cube",
            "Washington DC - iPhone 17 Pro (Apple Log 2 to Rec.709)",
        ),
        "yt_9fZr-3L9L0k_sf_from7s": (
            "San_Francisco__Apple_Log_2_.cube",
            "San Francisco - iPhone 17 Pro (Apple Log 2 to Rec.709)",
        ),
    }

    yt_results = []
    for vid in yt_files:
        info = probe_video(vid)
        cube_fname, cube_title = name_map.get(
            vid.stem,
            (f"{vid.stem}__Apple_Log_2_.cube", f"{vid.stem} (Apple Log 2 to Rec.709)"),
        )
        cube_out = out_dir / cube_fname
        frames, _, _ = sample_frames(vid, num_frames=num_frames, max_width=max_width, bit_depth=16)

        res = pipe_max.trace_from_frames(
            frames,
            cube_out,
            info,
            title=cube_title,
        )

        log_env = {
            "p5": round(float(np.percentile(res.reconstructed_log_frames, 5)), 4),
            "median": round(float(np.percentile(res.reconstructed_log_frames, 50)), 4),
            "p95": round(float(np.percentile(res.reconstructed_log_frames, 95)), 4),
        }
        entry = {
            "video": vid.name,
            "resolution": f"{info.width}x{info.height}",
            "duration_s": round(info.duration, 2),
            "frames_analyzed": len(frames),
            "working_width": max_width,
            "solver_samples": max_samples,
            "irls_iters": irls_iters,
            "cube_path": str(cube_out),
            "cube_title": cube_title,
            "roundtrip_acc": round(res.roundtrip_report.accuracy_pct, 2),
            "roundtrip_psnr": round(res.roundtrip_report.psnr_db, 2),
            "roundtrip_ssim": round(res.roundtrip_report.ssim, 4),
            "roundtrip_deltaE2000": round(res.roundtrip_report.delta_e_2000_mean or 0.0, 2),
            "gamut_coverage_pct": round(res.gamut_coverage_pct, 2),
            "fit_mae": round(res.fit_mae, 5),
            "reconstructed_log_envelope": log_env,
        }
        yt_results.append(entry)
        print(
            f"[YT MAXED] {vid.name} -> {cube_out.name} | "
            f"HeldOut RoundTrip={entry['roundtrip_acc']}% | PSNR={entry['roundtrip_psnr']}dB | "
            f"SSIM={entry['roundtrip_ssim']} | dE2000={entry['roundtrip_deltaE2000']} | "
            f"Gamut={entry['gamut_coverage_pct']}% | LogEnv={log_env}",
            flush=True,
        )
    return yt_results


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--youtube-only", action="store_true", help="Run only YouTube MAXed-out benchmark")
    args = parser.parse_args()

    out_json = Path("benchmark/results/benchmark_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}

    paired = existing.get("paired") if args.youtube_only else run_paired_benchmark()
    yt = run_youtube_benchmark()
    summary = {"paired": paired, "youtube": yt}
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps({"paired_clean": paired["clean_all"] if paired else None, "paired_h264": paired["compressed_all"] if paired else None, "youtube": yt}, indent=2))


if __name__ == "__main__":
    main()
