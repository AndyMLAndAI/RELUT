"""Sparse Tetrahedral IRLS 3D LUT solver (Main Stage 2 Engine)."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from relut.color.cube_io import apply_lut_tetrahedral, tetrahedral_barycentric_weights
from relut.color.profiles import AppleLog2Profile, LogProfile
from relut.stage2.prior import fit_canonical_forward_prior


@dataclass
class LutSolveResult:
    table: np.ndarray            # (N, N, N, 3) float32 [B, G, R]
    prior_table: np.ndarray      # (N, N, N, 3) global parametric prior
    gamut_coverage_pct: float    # % of 33^3 cells supported by video observations
    fit_mae: float               # Weighted fit MAE on sampled points
    num_samples: int             # Number of pixel observations used


def _build_3d_laplacian(size: int) -> sparse.csr_matrix:
    """Build finite-difference 1st + 2nd order 3D smoothness matrix on (N^3,) flattened [B, G, R] grid."""
    if size < 2:
        raise ValueError(f"LUT size must be >= 2, got {size}")
    n3 = size**3
    idx = np.arange(n3, dtype=np.int32).reshape(size, size, size)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    row_offset = 0

    def _add_diff(a: np.ndarray, b: np.ndarray, weight: float) -> None:
        nonlocal row_offset
        af = a.ravel()
        bf = b.ravel()
        m = af.shape[0]
        r_idx = np.arange(row_offset, row_offset + m, dtype=np.int32)
        rows.extend([r_idx, r_idx])
        cols.extend([af, bf])
        vals.extend([np.full(m, weight, dtype=np.float64), np.full(m, -weight, dtype=np.float64)])
        row_offset += m

    # First-order gradient smoothing across B, G, R axes (stabilizes sparse corners)
    _add_diff(idx[:-1, :, :], idx[1:, :, :], 0.35)
    _add_diff(idx[:, :-1, :], idx[:, 1:, :], 0.35)
    _add_diff(idx[:, :, :-1], idx[:, :, 1:], 0.35)

    # Second-order Laplacian along B, G, R axes (smooth curvature without flattening gradients)
    def _add_lap(lo: np.ndarray, mid: np.ndarray, hi: np.ndarray, weight: float) -> None:
        nonlocal row_offset
        lf, mf, hf = lo.ravel(), mid.ravel(), hi.ravel()
        m = mf.shape[0]
        r_idx = np.arange(row_offset, row_offset + m, dtype=np.int32)
        rows.extend([r_idx, r_idx, r_idx])
        cols.extend([lf, mf, hf])
        vals.extend(
            [
                np.full(m, weight, dtype=np.float64),
                np.full(m, -2.0 * weight, dtype=np.float64),
                np.full(m, weight, dtype=np.float64),
            ]
        )
        row_offset += m

    _add_lap(idx[:-2, :, :], idx[1:-1, :, :], idx[2:, :, :], 1.0)
    _add_lap(idx[:, :-2, :], idx[:, 1:-1, :], idx[:, 2:, :], 1.0)
    _add_lap(idx[:, :, :-2], idx[:, :, 1:-1], idx[:, :, 2:], 1.0)

    all_r = np.concatenate(rows)
    all_c = np.concatenate(cols)
    all_v = np.concatenate(vals)
    return sparse.csr_matrix((all_v, (all_r, all_c)), shape=(row_offset, n3))


def _compute_spatial_edge_weights(frames_y: np.ndarray) -> np.ndarray:
    """Downweight high spatial-gradient edges to reject 4:2:0 chroma bleeding & ringing."""
    weights = np.empty(frames_y.shape[:3], dtype=np.float32)
    for i in range(frames_y.shape[0]):
        img = frames_y[i]
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(np.mean(gx * gx + gy * gy, axis=-1))
        weights[i] = 1.0 / (1.0 + 18.0 * grad)
    return weights


def _stratified_color_sample(
    x_pts: np.ndarray,
    y_pts: np.ndarray,
    weights: np.ndarray,
    max_samples: int = 90_000,
    bins_per_axis: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsample and balance pixels across 3D color bins so rare tones aren't drowned by sky/walls."""
    m = x_pts.shape[0]
    coords = np.clip((x_pts * (bins_per_axis - 1)).astype(np.int32), 0, bins_per_axis - 1)
    bin_ids = coords[:, 0] * (bins_per_axis**2) + coords[:, 1] * bins_per_axis + coords[:, 2]

    # Inverse square-root bin frequency weighting
    counts = np.bincount(bin_ids, minlength=bins_per_axis**3)
    bin_bal = 1.0 / np.sqrt(np.maximum(counts[bin_ids], 1.0))
    balanced_w = weights * bin_bal.astype(np.float32)

    if m > max_samples:
        # Stratified probabilistic sampling favoring diverse color bins & high confidence
        prob = np.maximum(np.nan_to_num(balanced_w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64), 1e-12)
        prob = prob / np.sum(prob)
        rng = np.random.default_rng(12345)
        sel = rng.choice(m, size=max_samples, replace=False, p=prob)
        return x_pts[sel], y_pts[sel], np.ones(max_samples, dtype=np.float32) * max(float(np.mean(weights[sel])), 1e-6)

    balanced_w = balanced_w / max(float(np.mean(balanced_w)), 1e-8)
    return x_pts, y_pts, balanced_w


class TetrahedralLUTSolver:
    """Deterministic Sparse Tetrahedral IRLS 3D LUT Solver."""

    def __init__(
        self,
        profile: LogProfile | None = None,
        lut_size: int = 33,
        smooth_weight: float = 0.08,
        prior_weight: float = 0.012,
        irls_iters: int = 4,
        huber_delta: float = 0.025,
        max_samples: int = 90_000,
    ) -> None:
        self.profile = profile or AppleLog2Profile()
        self.lut_size = lut_size
        self.smooth_weight = smooth_weight
        self.prior_weight = prior_weight
        self.irls_iters = irls_iters
        self.huber_delta = huber_delta
        self.max_samples = max_samples
        self._lap_mat = _build_3d_laplacian(lut_size)
        self._ltl = (self._lap_mat.T @ self._lap_mat).tocsr()

    def solve(
        self,
        x_log_frames: np.ndarray,
        y_graded_frames: np.ndarray,
        reliability_weights: np.ndarray | None = None,
    ) -> LutSolveResult:
        """Fit a 33x33x3 .cube LUT mapping x_log_frames -> y_graded_frames."""
        x_arr = np.clip(np.asarray(x_log_frames, dtype=np.float32), 0.0, 1.0)
        y_arr = np.clip(np.asarray(y_graded_frames, dtype=np.float32), 0.0, 1.0)
        if x_arr.ndim == 3:
            x_arr = x_arr[None, ...]
        if y_arr.ndim == 3:
            y_arr = y_arr[None, ...]
        if x_arr.ndim != 4 or x_arr.shape[-1] != 3 or x_arr.size == 0:
            raise ValueError(f"Expected non-empty (N, H, W, 3) frames, got {x_arr.shape}")
        if x_arr.shape != y_arr.shape:
            raise ValueError(f"Shape mismatch between x_log_frames {x_arr.shape} and y_graded_frames {y_arr.shape}")
        x_arr = np.nan_to_num(x_arr, nan=0.0, posinf=1.0, neginf=0.0)
        y_arr = np.nan_to_num(y_arr, nan=0.0, posinf=1.0, neginf=0.0)

        edge_w = _compute_spatial_edge_weights(y_arr)
        if reliability_weights is not None:
            rel_w = np.clip(np.nan_to_num(np.asarray(reliability_weights, dtype=np.float32), nan=0.02), 0.02, 1.0)
            if rel_w.ndim == 2:
                rel_w = rel_w[None, ...]
            if rel_w.shape != x_arr.shape[:3]:
                raise ValueError(f"reliability_weights shape {rel_w.shape} does not match frames {x_arr.shape[:3]}")
            comb_w = edge_w * rel_w
        else:
            comb_w = edge_w

        x_flat = x_arr.reshape(-1, 3)
        y_flat = y_arr.reshape(-1, 3)
        w_flat = comb_w.reshape(-1)

        # Fit global parametric prior across all pixels (subsampled internally)
        prior_table = fit_canonical_forward_prior(
            x_flat,
            y_flat,
            w_flat,
            profile=self.profile,
            lut_size=self.lut_size,
        )
        prior_flat = prior_table.reshape(-1, 3).astype(np.float64)

        # Stratified sample for sparse tetrahedral solve
        sx, sy, sw = _stratified_color_sample(
            x_flat,
            y_flat,
            w_flat,
            max_samples=self.max_samples,
        )
        m = sx.shape[0]
        n3 = self.lut_size**3

        idx, bw = tetrahedral_barycentric_weights(sx, size=self.lut_size)
        rows = np.repeat(np.arange(m, dtype=np.int32), 4)
        cols = idx.reshape(-1)
        vals = bw.reshape(-1).astype(np.float64)
        a_mat = sparse.csr_matrix((vals, (rows, cols)), shape=(m, n3))

        # Gamut coverage: fraction of 33^3 cells receiving meaningful tetrahedral support
        cell_support = np.asarray(a_mat.sum(axis=0)).ravel()
        gamut_cov = float(np.mean(cell_support > 0.25) * 100.0)

        # Scale smoothness & prior regularization relative to mean data weight per cell
        data_scale = max(float(np.sum(sw)) / max(float(np.sum(cell_support > 0.25)), 1.0), 1.0)
        lam_smooth = self.smooth_weight * data_scale
        lam_prior = self.prior_weight * data_scale

        reg_mat = (lam_smooth * self._ltl) + sparse.diags(np.full(n3, lam_prior, dtype=np.float64))
        reg_rhs = (lam_prior * prior_flat) + (lam_smooth * (self._ltl @ prior_flat))

        sol = prior_flat.copy()
        irls_w = sw.astype(np.float64)
        sy64 = sy.astype(np.float64)

        for it in range(self.irls_iters):
            w_diag = sparse.diags(irls_w)
            ata = (a_mat.T @ w_diag @ a_mat).tocsr()
            sys_mat = (ata + reg_mat).tocsr()
            aty = a_mat.T @ (irls_w[:, None] * sy64)
            rhs_all = aty + reg_rhs

            # Jacobi diagonal preconditioner for fast CG convergence on CPU
            diag_inv = 1.0 / np.maximum(sys_mat.diagonal(), 1e-8)
            m_pre = sparse.linalg.LinearOperator((n3, n3), matvec=lambda v, d=diag_inv: d * v)

            for ch in range(3):
                x_ch, _ = cg(sys_mat, rhs_all[:, ch], x0=sol[:, ch], M=m_pre, rtol=1e-4, maxiter=160)
                if np.all(np.isfinite(x_ch)):
                    sol[:, ch] = x_ch

            if it < self.irls_iters - 1:
                pred = a_mat @ sol
                err = np.sqrt(np.mean(np.square(pred - sy64), axis=1))
                # Huber robust downweighting of remaining outlier pixels
                huber = np.where(err <= self.huber_delta, 1.0, self.huber_delta / np.maximum(err, 1e-8))
                irls_w = sw.astype(np.float64) * huber

        table = np.clip(sol, 0.0, 1.0).reshape(self.lut_size, self.lut_size, self.lut_size, 3).astype(np.float32)
        pred_sample = apply_lut_tetrahedral(table, sx)
        fit_mae = float(np.mean(np.abs(pred_sample - sy)))

        return LutSolveResult(
            table=table,
            prior_table=prior_table,
            gamut_coverage_pct=gamut_cov,
            fit_mae=fit_mae,
            num_samples=m,
        )
