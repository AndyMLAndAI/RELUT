"""Keyframe caching and precomputed LUT-manifold dataset for Stage 1 training."""

from __future__ import annotations

from pathlib import Path
import time
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from relut.color.cube_io import apply_lut_tetrahedral, load_cube
from relut.color.profiles import AppleLog2Profile, LogProfile
from relut.color.synthetic_luts import generate_synthetic_lut
from relut.stage1.algorithm import AlgorithmicDegrader
from relut.stage1.sprinkles import prepare_sprinkle_inputs
from relut.video.io import sample_frames


def prepare_cached_raw_clips(
    raw_dir: str | Path,
    cache_dir: str | Path,
    num_frames: int = 8,
    max_width: int = 320,
) -> list[Path]:
    """Decode and cache 16-bit compressed .npy keyframes from RAW/*.mov for fast CPU training."""
    raw_p = Path(raw_dir)
    cache_p = Path(cache_dir)
    cache_p.mkdir(parents=True, exist_ok=True)
    cached: list[Path] = []

    for mov in sorted(p for p in raw_p.iterdir() if p.is_file() and p.suffix.lower() == ".mov"):
        out_npy = cache_p / f"{mov.stem}_{num_frames}f_{max_width}w.npy"
        if not out_npy.exists():
            frames, _, _ = sample_frames(mov, num_frames=num_frames, max_width=max_width, bit_depth=16)
            np.save(out_npy, np.round(np.clip(frames, 0.0, 1.0) * 65535.0).astype(np.uint16))
        cached.append(out_npy)
    return cached


def _simulate_youtube_degradation(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate 4:2:0 chroma subsampling + H.264/VP9 JPEG-like compression artifacts."""
    n, h, w, _ = frames.shape
    out = frames.copy()
    if rng.random() < 0.65:
        for i in range(n):
            bgr = np.round(np.clip(out[i, ..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
            ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            cr_dn = cv2.resize(ycrcb[..., 1], (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
            cb_dn = cv2.resize(ycrcb[..., 2], (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
            ycrcb[..., 1] = cv2.resize(cr_dn, (w, h), interpolation=cv2.INTER_LINEAR)
            ycrcb[..., 2] = cv2.resize(cb_dn, (w, h), interpolation=cv2.INTER_LINEAR)
            bgr_sub = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
            if rng.random() < 0.60:
                quality = int(rng.integers(76, 95))
                ok, enc = cv2.imencode(".jpg", bgr_sub, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok:
                    decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    if decoded is not None:
                        bgr_sub = decoded
            out[i] = bgr_sub[..., ::-1].astype(np.float32) / 255.0
    return out


class PrecomputedGradedDataset(Dataset):
    """Precomputed episode dataset of (Graded_709, Algo_Base, GroundTruth_Log, LUT_Feats)."""

    def __init__(
        self,
        cached_npy_paths: list[Path],
        train_lut_paths: list[Path] | None = None,
        profile: LogProfile | None = None,
        num_episodes: int = 240,
        frames_per_episode: int = 3,
        crop_hw: tuple[int, int] = (96, 160),
        seed: int = 42,
    ) -> None:
        if num_episodes < 1:
            raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")
        if frames_per_episode < 1:
            raise ValueError(f"frames_per_episode must be >= 1, got {frames_per_episode}")
        self.profile = profile or AppleLog2Profile()
        algo = AlgorithmicDegrader(profile=self.profile)
        clips = [(np.load(p).astype(np.float32) / 65535.0) for p in cached_npy_paths]
        if not clips:
            raise ValueError("No cached raw clips provided to PrecomputedGradedDataset")
        train_luts = [load_cube(p).table for p in (train_lut_paths or [])]

        rng = np.random.default_rng(seed)
        ch, cw = crop_hw
        k = frames_per_episode

        self.y_u16 = np.empty((num_episodes, k, ch, cw, 3), dtype=np.uint16)
        self.x_algo_u16 = np.empty((num_episodes, k, ch, cw, 3), dtype=np.uint16)
        self.x_gt_u16 = np.empty((num_episodes, k, ch, cw, 3), dtype=np.uint16)
        self.lut_feats = np.empty((num_episodes, 18), dtype=np.float32)

        t0 = time.perf_counter()
        for i in range(num_episodes):
            clip = clips[int(rng.integers(0, len(clips)))]
            n_total, h, w, _ = clip.shape
            frame_idx = sorted(rng.choice(n_total, size=k, replace=(n_total < k)))
            x_frames = clip[frame_idx]

            if h >= ch and w >= cw and rng.random() < 0.45:
                y0 = int(rng.integers(0, h - ch + 1))
                x0 = int(rng.integers(0, w - cw + 1))
                x_gt = x_frames[:, y0 : y0 + ch, x0 : x0 + cw, :]
            else:
                x_gt = np.stack(
                    [cv2.resize(fr, (cw, ch), interpolation=cv2.INTER_AREA) for fr in x_frames],
                    axis=0,
                )

            if rng.random() < 0.50:
                cam_scale = float(np.exp(rng.uniform(np.log(0.45), np.log(1.30))))
                lin_scene = self.profile.log_to_linear(x_gt) * cam_scale
                x_gt = self.profile.linear_to_log(lin_scene).astype(np.float32)

            if train_luts:
                if rng.random() < 0.45:
                    lut = train_luts[int(rng.integers(0, len(train_luts)))].copy()
                else:
                    i1, i2 = rng.choice(len(train_luts), size=2, replace=True)
                    alpha = float(rng.uniform(0.15, 0.85))
                    lut = (alpha * train_luts[i1] + (1.0 - alpha) * train_luts[i2]).astype(np.float32)
            else:
                lut = generate_synthetic_lut(rng, profile=self.profile, size=33)

            y_graded = apply_lut_tetrahedral(lut, x_gt)
            y_graded = _simulate_youtube_degradation(y_graded, rng)

            x_algo, params = algo.reconstruct_log(y_graded)
            feats_t = prepare_sprinkle_inputs(y_graded, params)

            self.y_u16[i] = np.round(np.clip(y_graded, 0.0, 1.0) * 65535.0).astype(np.uint16)
            self.x_algo_u16[i] = np.round(np.clip(x_algo, 0.0, 1.0) * 65535.0).astype(np.uint16)
            self.x_gt_u16[i] = np.round(np.clip(x_gt, 0.0, 1.0) * 65535.0).astype(np.uint16)
            self.lut_feats[i] = feats_t.squeeze(0).numpy()

        print(f"Precomputed {num_episodes} episodes in {time.perf_counter() - t0:.1f}s", flush=True)

    def __len__(self) -> int:
        return self.y_u16.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "y_frames": torch.from_numpy(self.y_u16[idx].astype(np.float32) / 65535.0),
            "x_algo": torch.from_numpy(self.x_algo_u16[idx].astype(np.float32) / 65535.0),
            "x_gt": torch.from_numpy(self.x_gt_u16[idx].astype(np.float32) / 65535.0),
            "lut_feats": torch.from_numpy(self.lut_feats[idx]),
        }
