"""Training script for Stage 1 scene-invariant AI residual 'sprinkles' atop AlgorithmicDegrader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from relut.color.cube_io import apply_lut_tetrahedral, load_cube
from relut.color.profiles import AppleLog2Profile
from relut.stage1.algorithm import AlgorithmicDegrader
from relut.stage1.dataset import PrecomputedGradedDataset, prepare_cached_raw_clips
from relut.stage1.sprinkles import Stage1SprinklesModule, prepare_sprinkle_inputs


def _res_coeff_penalty(delta_curves: torch.Tensor) -> torch.Tensor:
    smooth = torch.mean(torch.square(delta_curves[:, :, 1:] - delta_curves[:, :, :-1]))
    mag = torch.mean(torch.square(delta_curves))
    return 0.08 * smooth + 0.005 * mag


def prepare_val_episodes(
    algo: AlgorithmicDegrader,
    val_clips: list[np.ndarray],
    lut_paths: list[Path],
) -> list[dict]:
    episodes = []
    for lp in lut_paths:
        lut = load_cube(lp)
        is_bw = ("B_W" in lp.stem) or ("B&W" in lp.stem)
        for x_gt in val_clips:
            y = apply_lut_tetrahedral(lut, x_gt)
            x_algo, params = algo.reconstruct_log(y)
            lut_feats = prepare_sprinkle_inputs(y, params)
            episodes.append(
                {
                    "lut_name": lp.stem,
                    "is_bw": is_bw,
                    "x_gt": x_gt,
                    "y_t": torch.from_numpy(y).unsqueeze(0),
                    "xa_t": torch.from_numpy(x_algo).unsqueeze(0),
                    "lut_feats": lut_feats,
                    "algo_acc": float((1.0 - np.mean(np.abs(x_algo - x_gt))) * 100.0),
                }
            )
    return episodes


@torch.no_grad()
def evaluate_cached_val_episodes(
    model: Stage1SprinklesModule | None,
    val_episodes: list[dict],
) -> tuple[float, float, dict[str, float]]:
    per_lut_accs: dict[str, list[float]] = {}
    all_accs: list[float] = []
    chroma_accs: list[float] = []
    for ep in val_episodes:
        if model is None:
            acc = ep["algo_acc"]
        else:
            x_hat, _, _, _, _ = model(ep["y_t"], ep["xa_t"], ep["lut_feats"])
            x_np = x_hat.squeeze(0).cpu().numpy()
            acc = float((1.0 - np.mean(np.abs(x_np - ep["x_gt"]))) * 100.0)
        per_lut_accs.setdefault(ep["lut_name"], []).append(acc)
        all_accs.append(acc)
        if not ep["is_bw"]:
            chroma_accs.append(acc)
    per_lut = {k: float(np.mean(v)) for k, v in per_lut_accs.items()}
    return float(np.mean(all_accs)), float(np.mean(chroma_accs or all_accs)), per_lut


def train_sprinkles(
    raw_dir: str | Path = "RAW",
    luts_dir: str | Path = "LUTs",
    cache_dir: str | Path = "cache/raw_keyframes",
    out_dir: str | Path = "checkpoints",
    epochs: int = 20,
    num_episodes: int = 240,
    batch_size: int = 8,
    lr: float = 1.2e-3,
    val_clip_names: tuple[str, ...] = (
        "VP_18Pro_4K60P_AppleLog2_02.mov",
        "VP_18Pro_4K60P_AppleLog2_03.mov",
    ),
    val_lut_names: tuple[str, ...] = (
        "Soft_Portrait__Apple_Log_2_.cube",
        "Warm_Golden_Hour__Apple_Log_2_.cube",
    ),
    seed: int = 42,
) -> Path:
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    torch.manual_seed(seed)
    np.random.seed(seed)

    cached = prepare_cached_raw_clips(raw_dir, cache_dir, num_frames=8, max_width=320)
    if not cached:
        raise ValueError(f"No .mov RAW clips found in {raw_dir}")
    val_stems = {Path(n).stem for n in val_clip_names}
    train_npy = [p for p in cached if not any(p.stem.startswith(vs) for vs in val_stems)]
    val_npy = [p for p in cached if any(p.stem.startswith(vs) for vs in val_stems)]
    if not train_npy or not val_npy:
        if len(cached) == 1:
            train_npy, val_npy = cached, cached
        else:
            split = max(1, len(cached) - 2)
            train_npy, val_npy = cached[:split], cached[split:]

    val_clips = [(np.load(p).astype(np.float32) / 65535.0)[:4] for p in val_npy]
    all_luts = sorted(Path(luts_dir).glob("*.cube"))
    if not all_luts:
        raise ValueError(f"No .cube LUT files found in {luts_dir}")
    val_lut_set = set(val_lut_names)
    train_luts = [p for p in all_luts if p.name not in val_lut_set]
    val_luts = [p for p in all_luts if p.name in val_lut_set] or all_luts

    profile = AppleLog2Profile()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "apple_log_2_sprinkles.pt"

    algo_recon = AlgorithmicDegrader(profile=profile)
    val_episodes_unseen = prepare_val_episodes(algo_recon, val_clips, val_luts)
    val_episodes_all = prepare_val_episodes(algo_recon, val_clips, all_luts)
    algo_unseen, _, algo_per_unseen = evaluate_cached_val_episodes(None, val_episodes_unseen)
    algo_all, algo_chroma, algo_per_lut = evaluate_cached_val_episodes(None, val_episodes_all)
    print(f"[Baseline Algo-Only] Unseen LUTs={algo_unseen:.2f}% | All 10 LUTs={algo_all:.2f}%", flush=True)

    dataset = PrecomputedGradedDataset(
        train_npy,
        train_lut_paths=train_luts,
        profile=profile,
        num_episodes=num_episodes,
        frames_per_episode=3,
        crop_hw=(96, 160),
        seed=seed,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = Stage1SprinklesModule()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Stage1SprinklesModule parameters: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

    best_val_acc = float("-inf")
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        losses = []
        for batch in loader:
            y_fr = batch["y_frames"]
            x_algo = batch["x_algo"]
            x_gt = batch["x_gt"]
            lut_feats = batch["lut_feats"]

            x_hat, x_global, _, gate, delta_curves = model(y_fr, x_algo, lut_feats)

            loss_l1 = F.l1_loss(x_hat, x_gt)
            loss_global = F.l1_loss(x_global, x_gt)
            loss_huber = F.smooth_l1_loss(x_hat, x_gt, beta=0.02)
            loss_res = _res_coeff_penalty(delta_curves)

            y_max = y_fr.max(dim=-1).values
            y_min = y_fr.min(dim=-1).values
            chroma = y_max - y_min
            clean_mid = ((y_max < 0.90) & (y_min > 0.04) & (chroma > 0.04)).float()
            loss_gate = torch.mean(gate * clean_mid)

            loss = loss_l1 + 0.40 * loss_global + 0.50 * loss_huber + loss_res + 0.005 * loss_gate
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        scheduler.step()
        elapsed = time.perf_counter() - t0

        model.eval()
        val_unseen, _, val_per_unseen = evaluate_cached_val_episodes(model, val_episodes_unseen)
        val_all, val_chroma, val_per_lut = evaluate_cached_val_episodes(model, val_episodes_all)

        print(
            f"Epoch {epoch:02d}/{epochs} ({elapsed:.1f}s) | loss={np.mean(losses):.4f} | "
            f"UnseenLUTs={val_unseen:.2f}% | All10={val_all:.2f}%",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_unseen_luts_acc": val_unseen,
                "val_all_acc": val_all,
                "val_chroma_acc": val_chroma,
            }
        )

        if val_unseen >= best_val_acc:
            best_val_acc = val_unseen
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "profile": profile.name,
                    "algo_only_unseen_acc": algo_unseen,
                    "algo_only_acc": algo_all,
                    "val_unseen_acc": val_unseen,
                    "val_all_acc": val_all,
                    "val_chroma_acc": val_chroma,
                    "beats_algo": bool(val_unseen >= algo_unseen),
                    "per_lut": val_per_lut,
                },
                ckpt_path,
            )

    report = {
        "algo_only_unseen_acc": algo_unseen,
        "algo_only_all_acc": algo_all,
        "algo_only_chroma_acc": algo_chroma,
        "algo_only_per_lut": algo_per_lut,
        "best_algo_plus_ai_unseen_acc": best_val_acc,
        "beats_algo": bool(best_val_acc >= algo_unseen),
        "history": history,
    }
    (out_path / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved best Stage 1 sprinkles checkpoint to {ckpt_path} (best unseen={best_val_acc:.2f}%)", flush=True)
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 AI sprinkles atop AlgorithmicDegrader")
    parser.add_argument("--raw-dir", default="RAW")
    parser.add_argument("--luts-dir", default="LUTs")
    parser.add_argument("--cache-dir", default="cache/raw_keyframes")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--num-episodes", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()
    train_sprinkles(
        raw_dir=args.raw_dir,
        luts_dir=args.luts_dir,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        num_episodes=args.num_episodes,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
