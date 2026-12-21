"""Lightweight, scene-invariant AI residual 'sprinkles' layered atop AlgorithmicDegrader."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from relut.color.profiles import AppleLog2Profile, LogProfile
from relut.stage1.algorithm import AlgorithmicDegrader, DegradeParams


def apply_1d_curves_torch(x: torch.Tensor, delta_knots: torch.Tensor) -> torch.Tensor:
    """Apply smooth per-channel 1D piecewise-linear residual curves (B, 3, K) to x (B, ..., 3)."""
    bsz = x.shape[0]
    k = delta_knots.shape[-1]
    if k < 2:
        raise ValueError(f"Expected at least 2 curve knots, got {k}")
    orig_shape = x.shape
    flat = x.reshape(bsz, -1, 3).clamp(0.0, 1.0)
    scaled = flat * (k - 1)
    idx0 = torch.floor(scaled).long().clamp(0, k - 2)
    frac = scaled - idx0
    idx1 = idx0 + 1

    out_ch = []
    for ch in range(3):
        knots = delta_knots[:, ch, :]
        v0 = torch.gather(knots, 1, idx0[..., ch])
        v1 = torch.gather(knots, 1, idx1[..., ch])
        out_ch.append(v0 + frac[..., ch] * (v1 - v0))
    delta = torch.stack(out_ch, dim=-1).reshape(orig_shape)
    return (x + delta).clamp(0.0, 1.0)


def extract_safe_lut_features(y_frames: np.ndarray, params: DegradeParams) -> np.ndarray:
    """Extract 18 scene-exposure-invariant LUT-signature features from graded frames & DegradeParams."""
    yf = y_frames.reshape(-1, 3).astype(np.float64)
    if yf.shape[0] > 32_000:
        yf = yf[:: yf.shape[0] // 32_000]
    p001 = np.percentile(yf, 0.1, axis=0)
    p999 = np.percentile(yf, 99.9, axis=0)
    yl = 0.2126 * yf[:, 0] + 0.7152 * yf[:, 1] + 0.0722 * yf[:, 2]
    yc = np.max(yf, axis=1) - np.min(yf, axis=1)

    min_floor = float(np.min(p001))
    has_floor = float(min_floor > 0.014)
    floor_val = float(np.clip(min_floor, 0.0, 0.12)) if has_floor else 0.0

    ceil_val = float(np.max(params.white_ceiling))
    has_ceil = float(ceil_val < 0.99)
    ceil_drop = float(np.clip(1.0 - ceil_val, 0.0, 0.15)) if has_ceil else 0.0

    # Zero-mean color casts in shadows, midtones, highlights (invariant to overall brightness)
    s_thresh = float(np.percentile(yl, 4.0))
    s_mask = yl <= max(s_thresh, 0.02)
    sm = yf[s_mask].mean(axis=0) if np.any(s_mask) else yf.mean(axis=0)
    sc = sm - sm.mean()
    h_thresh = float(np.percentile(yl, 94.0))
    h_mask = yl >= h_thresh
    hm = yf[h_mask].mean(axis=0) if np.any(h_mask) else yf.mean(axis=0)
    hc = hm - hm.mean()
    m_mask = (yl >= 0.25) & (yl <= 0.70)
    mm = yf[m_mask].mean(axis=0) if np.any(m_mask) else yf.mean(axis=0)
    mc = mm - mm.mean()

    # Chromatic spread & tone envelope confidence
    sat_90 = float(np.percentile(yc, 90.0))
    is_bw = float(params.is_monochrome)
    # Gate allowing luminance curve sprinkles only when reliable floor/ceiling cue exists
    env_active = max(has_floor, has_ceil)

    return np.array(
        [
            has_floor,
            floor_val,
            has_ceil,
            ceil_drop,
            env_active,
            is_bw,
            sat_90,
            float(params.contrast_correction),
            float(np.clip(np.percentile(yl, 95.0) - np.percentile(yl, 5.0), 0.0, 1.0)),
            sc[0], sc[1], sc[2],
            mc[0], mc[1], mc[2],
            hc[0], hc[1], hc[2],
        ],
        dtype=np.float32,
    )  # dim = 18


class SprinkleGlobalNet(nn.Module):
    """~6K-param scene-invariant LUT-signature residual predictor atop AlgorithmicDegrader.

    Predicts:
    1. A zero-mean 3-zone chromatic un-tinting curve adjustment (protects scene brightness!), and
    2. An envelope-gated 1D luminance curve adjustment active only when black-lift or highlight-cap
       LUT signatures are present (prevents darkening/brightening genuine low-key/high-key scenes).
    """

    def __init__(self, feat_dim: int = 18, num_knots: int = 17) -> None:
        super().__init__()
        self.num_knots = num_knots
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(48, 48),
            nn.SiLU(),
        )
        self.chroma_curve_head = nn.Linear(48, 3 * num_knots)
        self.luma_curve_head = nn.Linear(48, num_knots)
        self.mat_head = nn.Linear(48, 9)
        nn.init.zeros_(self.chroma_curve_head.weight)
        nn.init.zeros_(self.chroma_curve_head.bias)
        nn.init.zeros_(self.luma_curve_head.weight)
        nn.init.zeros_(self.luma_curve_head.bias)
        nn.init.zeros_(self.mat_head.weight)
        nn.init.zeros_(self.mat_head.bias)

    def predict_params(self, lut_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.mlp(lut_feats)
        # Zero-mean across RGB channels for pure chromatic/split-tone refinement
        dc_raw = 0.08 * torch.tanh(self.chroma_curve_head(h).reshape(-1, 3, self.num_knots))
        dc_chroma = dc_raw - dc_raw.mean(dim=1, keepdim=True)

        # Envelope-gated scalar luminance curve (index 4 in lut_feats is env_active in {0, 1})
        env_gate = lut_feats[:, 4:5].unsqueeze(-1)  # (B, 1, 1)
        dl_luma = 0.10 * torch.tanh(self.luma_curve_head(h)).unsqueeze(1) * env_gate  # (B, 1, K)

        delta_curves = dc_chroma + dl_luma  # (B, 3, K)
        # Keep row-sums near 0 on delta_mat so matrix adjusts color crosstalk without drifting luma
        dm_raw = 0.08 * torch.tanh(self.mat_head(h).reshape(-1, 3, 3))
        delta_mat = dm_raw - dm_raw.mean(dim=-1, keepdim=True)
        return delta_curves, delta_mat

    def forward_apply(
        self,
        x_algo: torch.Tensor,
        lut_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze_frame = False
        if x_algo.ndim == 4:
            x_algo = x_algo.unsqueeze(1)
            squeeze_frame = True

        delta_curves, delta_mat = self.predict_params(lut_feats)
        x_c = apply_1d_curves_torch(x_algo, delta_curves)
        mat = torch.eye(3, device=x_algo.device, dtype=x_algo.dtype).unsqueeze(0) + delta_mat
        x_global = torch.einsum("bnhwc,bdc->bnhwd", x_c, mat).clamp(0.0, 1.0)
        if squeeze_frame:
            x_global = x_global.squeeze(1)
        return x_global, delta_curves


class SprinkleLocalNet(nn.Module):
    """~6K-param strictly gated local refiner active ONLY on clipped/crushed/monochrome zones."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(9, 12, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(12, 5, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def build_features(y_graded: torch.Tensor, x_global: torch.Tensor) -> torch.Tensor:
        y_max = y_graded.max(dim=-1, keepdim=True).values
        y_min = y_graded.min(dim=-1, keepdim=True).values
        clip_hi = F.relu(y_max - 0.88) / 0.12
        clip_lo = F.relu(0.06 - y_min) / 0.06
        chroma = y_max - y_min
        return torch.cat([y_graded, x_global, clip_hi, clip_lo, chroma], dim=-1).permute(0, 3, 1, 2)

    def forward(
        self,
        y_graded: torch.Tensor,
        x_global: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.net(self.build_features(y_graded, x_global))
        out = self.head(feat).permute(0, 2, 3, 1)
        delta_local = 0.10 * torch.tanh(out[..., :3])
        gate = torch.sigmoid(out[..., 3:4] - 1.5)
        reliability = torch.sigmoid(out[..., 4:5] + 1.5).squeeze(-1)

        y_max = y_graded.max(dim=-1).values
        y_min = y_graded.min(dim=-1).values
        chroma = y_max - y_min
        hi_zone = (F.relu(y_max - 0.90) / 0.10).clamp(0.0, 1.0)
        lo_zone = (F.relu(0.04 - y_min) / 0.04).clamp(0.0, 1.0)
        mono_zone = (F.relu(0.035 - chroma) / 0.035).clamp(0.0, 1.0)
        active_mask = torch.maximum(torch.maximum(hi_zone, lo_zone), 0.35 * mono_zone)

        clip_penalty = 1.0 - 0.7 * (F.relu(y_max - 0.94) / 0.06).clamp(0.0, 1.0)
        crush_penalty = 1.0 - 0.5 * (F.relu(0.025 - y_min) / 0.025).clamp(0.0, 1.0)
        reliability = (reliability * clip_penalty * crush_penalty).clamp(0.05, 1.0)

        eff_gate = gate.squeeze(-1) * active_mask
        x_hat = (x_global + eff_gate.unsqueeze(-1) * delta_local).clamp(0.0, 1.0)
        return x_hat, reliability, eff_gate


class Stage1SprinklesModule(nn.Module):
    """Combined ~12K-param scene-invariant AI Sprinkles module."""

    def __init__(self) -> None:
        super().__init__()
        self.global_net = SprinkleGlobalNet()
        self.local_net = SprinkleLocalNet()

    def forward(
        self,
        y_frames: torch.Tensor,
        x_algo_frames: torch.Tensor,
        lut_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_global, delta_curves = self.global_net.forward_apply(x_algo_frames, lut_feats)
        bsz, n_fr, h, w, _ = y_frames.shape
        x_hat, reliability, gate = self.local_net(
            y_frames.reshape(bsz * n_fr, h, w, 3),
            x_global.reshape(bsz * n_fr, h, w, 3),
        )
        return (
            x_hat.reshape(bsz, n_fr, h, w, 3),
            x_global,
            reliability.reshape(bsz, n_fr, h, w),
            gate.reshape(bsz, n_fr, h, w),
            delta_curves,
        )


def prepare_sprinkle_inputs(
    y_frames: np.ndarray,
    params: DegradeParams,
) -> torch.Tensor:
    """Prepare lut_feats tensor (1, 18) for SprinkleGlobalNet."""
    return torch.from_numpy(extract_safe_lut_features(y_frames, params)).unsqueeze(0)


class BlindLogReconstructor:
    """Unified Stage 1 Reconstructor supporting Algorithm-Only and Algorithm + AI Sprinkles."""

    def __init__(
        self,
        profile: LogProfile | None = None,
        checkpoint_path: str | Path | None = None,
        use_sprinkles: bool = True,
        device: str = "cpu",
    ) -> None:
        self.profile = profile or AppleLog2Profile()
        self.algorithm = AlgorithmicDegrader(profile=self.profile)
        self.device = torch.device(device)
        self.sprinkles: Stage1SprinklesModule | None = None
        self.use_sprinkles = use_sprinkles

        if use_sprinkles and checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            mod = Stage1SprinklesModule().to(self.device)
            mod.load_state_dict(state)
            mod.eval()
            self.sprinkles = mod

    @torch.no_grad()
    def reconstruct(
        self,
        graded_frames: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, DegradeParams]:
        """Reconstruct Log frames from graded Rec.709 frames (N, H, W, 3)."""
        y_np = np.clip(np.asarray(graded_frames, dtype=np.float32), 0.0, 1.0)
        if y_np.ndim == 3:
            y_np = y_np[None, ...]

        x_algo, params = self.algorithm.reconstruct_log(y_np)

        y_max = np.max(y_np, axis=-1)
        y_min = np.min(y_np, axis=-1)
        rel_algo = (
            (1.0 - 0.7 * np.clip((y_max - 0.94) / 0.06, 0.0, 1.0))
            * (1.0 - 0.5 * np.clip((0.025 - y_min) / 0.025, 0.0, 1.0))
        ).astype(np.float32)

        if not self.use_sprinkles or self.sprinkles is None:
            return x_algo, x_algo, rel_algo, params

        lut_feats = prepare_sprinkle_inputs(y_np, params).to(self.device)
        y_t = torch.from_numpy(np.ascontiguousarray(y_np)).unsqueeze(0).to(self.device)
        x_a_t = torch.from_numpy(np.ascontiguousarray(x_algo)).unsqueeze(0).to(self.device)
        x_global, _ = self.sprinkles.global_net.forward_apply(x_a_t, lut_feats)

        _, h, w, _ = y_np.shape
        if w > 480:
            lw = 480
            lh = max(16, (int(round(h * (lw / w))) // 2) * 2)
            y_low = F.interpolate(y_t.squeeze(0).permute(0, 3, 1, 2), size=(lh, lw), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
            xg_low = F.interpolate(x_global.squeeze(0).permute(0, 3, 1, 2), size=(lh, lw), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
            x_loc_low, rel_low, _ = self.sprinkles.local_net(y_low, xg_low)
            delta_low = (x_loc_low - xg_low).permute(0, 3, 1, 2)
            delta_up = F.interpolate(delta_low, size=(h, w), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
            rel_up = F.interpolate(rel_low.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
            x_hat = (x_global.squeeze(0) + delta_up).clamp(0.0, 1.0).cpu().numpy()
            reliability = rel_up.clamp(0.05, 1.0).cpu().numpy()
        else:
            x_hat_t, rel_t, _ = self.sprinkles.local_net(y_t.squeeze(0), x_global.squeeze(0))
            x_hat = x_hat_t.cpu().numpy()
            reliability = rel_t.cpu().numpy()

        return x_hat.astype(np.float32), x_algo, reliability.astype(np.float32), params
