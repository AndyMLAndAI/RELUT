"""End-to-end RELUT pipeline: Stage 1 (Algo + AI Sprinkles) -> Stage 2 (Tetrahedral LUT)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import cv2
import numpy as np
from relut.color.cube_io import apply_lut_tetrahedral, load_cube, save_cube
from relut.color.lut_polish import diagnose_lut_cohesion
from relut.color.profiles import get_log_profile
from relut.metrics import AccuracyReport, evaluate_frames
from relut.stage1.sprinkles import BlindLogReconstructor
from relut.stage2.solver import LutSolveResult, TetrahedralLUTSolver
from relut.video.io import VideoInfo, decode_sequence_ffmpeg, export_frames_as_video, sample_frames

DEFAULT_CKPT = Path("checkpoints") / "apple_log_2_sprinkles.pt"


def _write_rgb_image(path: Path, rgb_float: np.ndarray) -> None:
    """Write a float [0, 1] RGB image to disk and fail loudly if OpenCV cannot encode it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = np.round(np.clip(rgb_float[..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Failed to write image: {path}")


@dataclass
class RelutResult:
    cube_path: Path
    profile_name: str
    video_info: VideoInfo
    gamut_coverage_pct: float
    fit_mae: float
    roundtrip_report: AccuracyReport
    algo_log_frames: np.ndarray
    reconstructed_log_frames: np.ndarray
    graded_sample_frames: np.ndarray
    roundtrip_graded_frames: np.ndarray
    lut_table: np.ndarray
    is_monochrome: bool
    exported_log_video: Path | None = None
    preview_images: dict[str, Path] | None = None

    def summary_dict(self) -> dict:
        return {
            "cube_path": str(self.cube_path),
            "profile_name": self.profile_name,
            "resolution": f"{self.video_info.width}x{self.video_info.height}",
            "fps": round(self.video_info.fps, 3),
            "duration_s": round(self.video_info.duration, 2),
            "gamut_coverage_pct": round(self.gamut_coverage_pct, 2),
            "fit_mae": round(self.fit_mae, 5),
            "is_monochrome": self.is_monochrome,
            "roundtrip": self.roundtrip_report.to_dict(),
            "exported_log_video": str(self.exported_log_video) if self.exported_log_video else None,
        }


class RelutPipeline:
    """Orchestrates blind Log reconstruction followed by sparse tetrahedral LUT retracing."""

    def __init__(
        self,
        profile_name: str = "apple_log_2",
        checkpoint_path: str | Path | None = DEFAULT_CKPT,
        use_sprinkles: bool = True,
        lut_size: int = 33,
    ) -> None:
        self.profile = get_log_profile(profile_name)
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
        self.reconstructor = BlindLogReconstructor(
            profile=self.profile,
            checkpoint_path=ckpt if (ckpt and ckpt.exists()) else None,
            use_sprinkles=use_sprinkles,
        )
        self.solver = TetrahedralLUTSolver(profile=self.profile, lut_size=lut_size)

    def trace_from_frames(
        self,
        graded_frames: np.ndarray,
        out_cube_path: str | Path,
        video_info: VideoInfo,
        title: str = "RELUT Recovered LUT",
        holdout_val_split: bool = True,
        progress_cb: Callable[[str, int], None] | None = None,
    ) -> RelutResult:
        """Run Stage 1 + Stage 2 directly on sampled graded frames (N, H, W, 3)."""
        frames_arr = np.clip(np.nan_to_num(np.asarray(graded_frames, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if frames_arr.ndim == 3:
            frames_arr = frames_arr[None, ...]
        if frames_arr.ndim != 4 or frames_arr.shape[-1] != 3 or frames_arr.size == 0:
            raise ValueError(f"Expected non-empty (N, H, W, 3) frames, got {frames_arr.shape}")

        x_hat, x_algo, reliability, params = self.reconstructor.reconstruct(frames_arr)

        if progress_cb:
            progress_cb(f"Stage 2: Solving {self.solver.lut_size}x{self.solver.lut_size}x3 Tetrahedral .cube LUT", 70)

        # Temporal holdout split for unbiased round-trip verification when >= 8 frames
        n = frames_arr.shape[0]
        if holdout_val_split and n >= 8:
            val_mask = np.zeros(n, dtype=bool)
            val_mask[1::4] = True  # Every 4th frame held out from LUT fitting
            fit_idx = ~val_mask
            val_idx = val_mask
        else:
            fit_idx = np.ones(n, dtype=bool)
            val_idx = np.ones(n, dtype=bool)

        solve_res: LutSolveResult = self.solver.solve(
            x_hat[fit_idx],
            frames_arr[fit_idx],
            reliability_weights=reliability[fit_idx],
        )

        comments = (
            f"Profile: {self.profile.display_name}",
            f"Gamut coverage: {solve_res.gamut_coverage_pct:.2f}%",
        )
        cube_out = save_cube(out_cube_path, solve_res.table, title=title, comments=comments)

        # Evaluate round-trip graded accuracy on held-out frames
        rt_val = apply_lut_tetrahedral(solve_res.table, x_hat[val_idx])
        rt_report = evaluate_frames(rt_val, frames_arr[val_idx], compute_de2000=True)
        rt_all = apply_lut_tetrahedral(solve_res.table, x_hat)

        return RelutResult(
            cube_path=cube_out,
            profile_name=self.profile.name,
            video_info=video_info,
            gamut_coverage_pct=solve_res.gamut_coverage_pct,
            fit_mae=solve_res.fit_mae,
            roundtrip_report=rt_report,
            algo_log_frames=x_algo,
            reconstructed_log_frames=x_hat,
            graded_sample_frames=frames_arr,
            roundtrip_graded_frames=rt_all,
            lut_table=solve_res.table,
            is_monochrome=params.is_monochrome,
        )

    def trace_video(
        self,
        graded_path: str | Path,
        out_cube_path: str | Path,
        num_frames: int = 24,
        max_width: int = 480,
        export_log_path: str | Path | None = None,
        preview_dir: str | Path | None = None,
        progress_cb: Callable[[str, int], None] | None = None,
    ) -> RelutResult:
        """Full video/image trace: sample -> Stage 1 Log -> Stage 2 .cube -> previews."""
        if num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {num_frames}")
        if max_width < 2:
            raise ValueError(f"max_width must be >= 2, got {max_width}")
        if progress_cb:
            progress_cb("Sampling frames from graded footage", 15)
        frames, _, info = sample_frames(graded_path, num_frames=num_frames, max_width=max_width, bit_depth=16)

        mode_label = (
            "Algorithm + AI Sprinkles"
            if self.reconstructor.sprinkles is not None
            else "Algorithm Only"
        )
        if progress_cb:
            progress_cb(f"Stage 1: Reconstructing {self.profile.display_name} ({mode_label})", 40)
        title = f"RELUT - {Path(graded_path).stem}"
        result = self.trace_from_frames(frames, out_cube_path, info, title=title, progress_cb=progress_cb)

        if export_log_path is not None:
            if progress_cb:
                progress_cb("Exporting reconstructed Log preview", 88)
            if info.is_image:
                out_img = Path(export_log_path)
                _write_rgb_image(out_img, result.reconstructed_log_frames[0])
                result.exported_log_video = out_img
            else:
                # Reconstruct smooth sequential clip sequence using fitted clip params (fast & memory-safe)
                seq_w = max(2, (min(info.width, 960) // 2) * 2)
                seq_h = max(2, int(round(info.height * (seq_w / info.width))) // 2 * 2)
                fps_out = max(1.0, min(info.fps, 24.0))
                max_fr = min(240, max(24, int(round(info.duration * fps_out))))
                seq_frames = decode_sequence_ffmpeg(Path(graded_path), fps_out=fps_out, width=seq_w, height=seq_h, max_frames=max_fr)
                x_seq, _, _, _ = self.reconstructor.reconstruct(seq_frames)
                result.exported_log_video = export_frames_as_video(x_seq, export_log_path, fps=fps_out)

        if preview_dir is not None:
            pdir = Path(preview_dir)
            pdir.mkdir(parents=True, exist_ok=True)
            mid = len(frames) // 2
            paths: dict[str, Path] = {}
            for key, arr in [
                ("graded", result.graded_sample_frames[mid]),
                ("algo_log", result.algo_log_frames[mid]),
                ("reconstructed_log", result.reconstructed_log_frames[mid]),
                ("roundtrip", result.roundtrip_graded_frames[mid]),
            ]:
                p = pdir / f"{key}.png"
                _write_rgb_image(p, arr)
                paths[key] = p
            result.preview_images = paths

        if progress_cb:
            progress_cb("Done", 100)
        return result

    def trace_multiple(
        self,
        graded_paths: list[str | Path],
        out_cube_path: str | Path,
        frames_per_clip: int = 16,
        max_width: int = 480,
        title: str = "RELUT Multi-Clip LUT",
        holdout_val_split: bool = True,
        progress_cb: Callable[[str, int], None] | None = None,
    ) -> RelutResult:
        """Trace one unified 3D .cube LUT pooled across multiple clips/images for richer gamut coverage."""
        if not graded_paths:
            raise ValueError("graded_paths must contain at least one video or image path")
        if frames_per_clip < 1:
            raise ValueError(f"frames_per_clip must be >= 1, got {frames_per_clip}")
        if max_width < 2:
            raise ValueError(f"max_width must be >= 2, got {max_width}")

        pooled_y: list[np.ndarray] = []
        pooled_x: list[np.ndarray] = []
        pooled_xa: list[np.ndarray] = []
        pooled_rel: list[np.ndarray] = []
        mono_flags: list[bool] = []
        first_info: VideoInfo | None = None
        target_hw: tuple[int, int] | None = None

        total_clips = len(graded_paths)
        for ci, gp in enumerate(graded_paths):
            if progress_cb:
                pct = 10 + int(45 * (ci / max(total_clips, 1)))
                progress_cb(f"Processing clip {ci + 1}/{total_clips}: {Path(gp).name}", pct)
            frames, _, info = sample_frames(gp, num_frames=frames_per_clip, max_width=max_width, bit_depth=16)
            if first_info is None:
                first_info = info
                target_hw = (frames.shape[1], frames.shape[2])
            elif (frames.shape[1], frames.shape[2]) != target_hw:
                th, tw = target_hw
                frames = np.stack(
                    [cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA) for fr in frames],
                    axis=0,
                )

            x_hat, x_algo, rel, params = self.reconstructor.reconstruct(frames)
            pooled_y.append(frames)
            pooled_x.append(x_hat)
            pooled_xa.append(x_algo)
            pooled_rel.append(rel)
            mono_flags.append(params.is_monochrome)

        all_y = np.concatenate(pooled_y, axis=0)
        all_x = np.concatenate(pooled_x, axis=0)
        all_xa = np.concatenate(pooled_xa, axis=0)
        all_rel = np.concatenate(pooled_rel, axis=0)

        if progress_cb:
            progress_cb(f"Solving unified {self.solver.lut_size}x{self.solver.lut_size}x3 .cube LUT", 70)

        n = all_y.shape[0]
        if holdout_val_split and n >= 8:
            val_mask = np.zeros(n, dtype=bool)
            val_mask[1::4] = True
            fit_idx = ~val_mask
            val_idx = val_mask
        else:
            fit_idx = np.ones(n, dtype=bool)
            val_idx = np.ones(n, dtype=bool)

        solve_res: LutSolveResult = self.solver.solve(
            all_x[fit_idx],
            all_y[fit_idx],
            reliability_weights=all_rel[fit_idx],
        )
        comments = (
            f"Profile: {self.profile.display_name}",
            f"Clips pooled: {total_clips} ({n} frames)",
            f"Gamut coverage: {solve_res.gamut_coverage_pct:.2f}%",
        )
        cube_out = save_cube(out_cube_path, solve_res.table, title=title, comments=comments)

        rt_val = apply_lut_tetrahedral(solve_res.table, all_x[val_idx])
        rt_report = evaluate_frames(rt_val, all_y[val_idx], compute_de2000=True)
        rt_all = apply_lut_tetrahedral(solve_res.table, all_x)

        if progress_cb:
            progress_cb("Done", 100)

        assert first_info is not None
        return RelutResult(
            cube_path=cube_out,
            profile_name=self.profile.name,
            video_info=first_info,
            gamut_coverage_pct=solve_res.gamut_coverage_pct,
            fit_mae=solve_res.fit_mae,
            roundtrip_report=rt_report,
            algo_log_frames=all_xa,
            reconstructed_log_frames=all_x,
            graded_sample_frames=all_y,
            roundtrip_graded_frames=rt_all,
            lut_table=solve_res.table,
            is_monochrome=all(mono_flags),
        )

    def evaluate_lut_on_footage(
        self,
        cube_path: str | Path,
        footage_paths: list[str | Path],
        num_frames_per_clip: int = 12,
        max_width: int = 480,
    ) -> dict:
        """Score a candidate .cube LUT iteration on footage (round-trip fidelity + cohesion score)."""
        if not footage_paths:
            raise ValueError("footage_paths must contain at least one video or image path")
        lut = load_cube(cube_path)

        per_clip: list[dict] = []
        acc_list: list[float] = []
        psnr_list: list[float] = []
        ssim_list: list[float] = []
        de_list: list[float] = []

        for fp in footage_paths:
            frames, _, _ = sample_frames(fp, num_frames=num_frames_per_clip, max_width=max_width, bit_depth=16)
            x_hat, _, _, _ = self.reconstructor.reconstruct(frames)
            pred = apply_lut_tetrahedral(lut, x_hat)
            rep = evaluate_frames(pred, frames, compute_de2000=True)
            acc_list.append(rep.accuracy_pct)
            psnr_list.append(rep.psnr_db)
            ssim_list.append(rep.ssim)
            if rep.delta_e_2000_mean is not None:
                de_list.append(rep.delta_e_2000_mean)
            per_clip.append(
                {
                    "path": str(fp),
                    "accuracy_pct": round(rep.accuracy_pct, 2),
                    "psnr_db": round(rep.psnr_db, 2),
                    "ssim": round(rep.ssim, 4),
                    "delta_e_2000": round(rep.delta_e_2000_mean, 3) if rep.delta_e_2000_mean is not None else None,
                }
            )

        diag = diagnose_lut_cohesion(cube_path, footage_paths=footage_paths, num_frames_per_clip=min(num_frames_per_clip, 12))
        mean_acc = float(np.mean(acc_list))
        cohesion = float(diag["cohesion_score"])
        # Balanced composite quality index rewarding both fidelity and family cohesion
        composite = round(0.60 * mean_acc + 0.40 * cohesion, 2)

        return {
            "cube_path": str(cube_path),
            "profile_name": self.profile.name,
            "mean_roundtrip_accuracy_pct": round(mean_acc, 2),
            "mean_psnr_db": round(float(np.mean(psnr_list)), 2),
            "mean_ssim": round(float(np.mean(ssim_list)), 4),
            "mean_delta_e_2000": round(float(np.mean(de_list)), 3) if de_list else None,
            "cohesion_score": cohesion,
            "composite_score": composite,
            "per_clip": per_clip,
            "issues": diag["issues"],
            "outlier_sectors": diag["outlier_sectors"],
            "recommended_next_steps": diag["recommended_next_steps"],
        }
