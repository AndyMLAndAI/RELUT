"""Disk-backed, frame-cached RELUT session manager optimized for AI-agent reiteration loops."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import re
import shutil
import uuid
import numpy as np

from relut.color.cube_io import apply_lut_tetrahedral, load_cube, save_cube
from relut.color.lut_edit import edit_color_balance, edit_hue_region
from relut.color.lut_polish import (
    _SECTOR_NAME_TO_DEG,
    analyze_footage_hue_distribution,
    anchor_lut_neutral_axis,
    compare_luts,
    diagnose_lut_cohesion,
    find_frames_with_hue,
    harmonize_lut_family,
    measure_hue_match,
    render_multi_row_contact_sheet,
    smooth_lut_3d,
)
from relut.color.profiles import get_log_profile
from relut.metrics import evaluate_frames
from relut.pipeline import DEFAULT_CKPT, RelutPipeline
from relut.video.io import sample_frames

SESSIONS_ROOT = Path("runs") / "sessions"


def _slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_")
    return s[:48] or "RELUT_Look"


def _compact_diag(diag: dict, verbose: bool = False) -> dict:
    """Distill diagnose_lut_cohesion into a concise, high-signal dict for LLM context windows."""
    outliers = [
        {"sector": name, **{k: v for k, v in info.items() if k != "center_hue_deg"}}
        for name, info in diag["sectors"].items()
        if name in diag["outlier_sectors"]
    ]
    outliers.sort(key=lambda r: r.get("family_outlier_score", 0.0), reverse=True)
    out = {
        "cohesion_score": diag["cohesion_score"],
        "inversions": diag["neutral_axis"]["inversions"],
        "laplacian_p99": diag["smoothness"]["laplacian_p99"],
        "midtone_chroma": diag["neutral_axis"]["midtone_chroma"],
        "shadow_clip_pct": diag["clipping_pct"]["shadows_zero"],
        "highlight_clip_pct": diag["clipping_pct"]["highlights_one"],
        "family_reference": diag["family_reference"],
        "outlier_sectors": diag["outlier_sectors"],
        "top_outliers": outliers if verbose else outliers[:5],
        "issues": diag["issues"],
    }
    if verbose:
        out["all_sectors"] = diag["sectors"]
    return out


class RelutSession:
    """Persistent workspace managing cached frames, immutable .cube iterations, scores, and rollback."""

    def __init__(self, session_dir: Path) -> None:
        self.dir = session_dir.resolve()
        self.meta_path = self.dir / "session.json"
        self.cache_path = self.dir / "cache.npz"
        self.versions_dir = self.dir / "versions"
        self.previews_dir = self.dir / "previews"
        if not self.meta_path.exists():
            raise FileNotFoundError(f"RELUT session not found: {self.dir}")
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

    @property
    def session_id(self) -> str:
        return self.meta["session_id"]

    def _save_meta(self) -> None:
        self.meta_path.write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    def _resolve_version(self, version: str | None) -> dict:
        if version is None:
            target = self.meta["current_version"]
        elif version == "best":
            target = self.meta["best_version"]
        elif version == "base":
            target = self.meta["versions"][0]["id"] if self.meta["versions"] else None
        else:
            target = version
        for v in self.meta["versions"]:
            if v["id"] == target:
                return v
        avail = [v["id"] for v in self.meta["versions"]]
        raise ValueError(f"Unknown version '{version}' in session '{self.session_id}'. Available: {avail}")

    def _next_version_id(self, tag: str) -> str:
        idx = len(self.meta["versions"])
        clean_tag = _slugify(tag).lower()[:20] or "edit"
        return f"v{idx}_{clean_tag}"

    def _load_cache(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Load cached per-clip (graded_frames, reconstructed_log_frames) for instant scoring."""
        if not self.cache_path.exists():
            raise RuntimeError(f"Session cache missing for '{self.session_id}'. Run extract_and_diagnose first.")
        data = np.load(self.cache_path)
        n_clips = int(data["n_clips"])
        y_list = [data[f"y_{i}"] for i in range(n_clips)]
        x_list = [data[f"x_{i}"] for i in range(n_clips)]
        return y_list, x_list

    def _save_cache(self, y_list: list[np.ndarray], x_list: list[np.ndarray]) -> None:
        payload: dict[str, np.ndarray] = {"n_clips": np.array(len(y_list), dtype=np.int32)}
        for i, (y, x) in enumerate(zip(y_list, x_list)):
            payload[f"y_{i}"] = np.asarray(y, dtype=np.float32)
            payload[f"x_{i}"] = np.asarray(x, dtype=np.float32)
        np.savez_compressed(self.cache_path, **payload)

    def _score_cube_cached(self, cube_path: Path) -> tuple[dict, dict]:
        """Instant sub-second scoring of any .cube iteration using cached frames + cohesion audit."""
        lut = load_cube(cube_path)
        y_list, x_list = self._load_cache()
        acc_l, psnr_l, ssim_l, de_l = [], [], [], []
        for y, x in zip(y_list, x_list):
            pred = apply_lut_tetrahedral(lut, x)
            rep = evaluate_frames(pred, y, compute_de2000=True)
            acc_l.append(rep.accuracy_pct)
            psnr_l.append(rep.psnr_db)
            ssim_l.append(rep.ssim)
            if rep.delta_e_2000_mean is not None:
                de_l.append(rep.delta_e_2000_mean)

        diag = diagnose_lut_cohesion(cube_path)
        mean_acc = float(np.mean(acc_l))
        cohesion = float(diag["cohesion_score"])
        composite = round(0.60 * mean_acc + 0.40 * cohesion, 2)
        scores = {
            "roundtrip_acc_pct": round(mean_acc, 2),
            "psnr_db": round(float(np.mean(psnr_l)), 2),
            "ssim": round(float(np.mean(ssim_l)), 4),
            "delta_e_2000": round(float(np.mean(de_l)), 3) if de_l else None,
            "cohesion_score": cohesion,
            "composite_score": composite,
            "inversions": diag["neutral_axis"]["inversions"],
            "laplacian_p99": diag["smoothness"]["laplacian_p99"],
            "midtone_chroma": diag["neutral_axis"]["midtone_chroma"],
            "outlier_count": len(diag["outlier_sectors"]),
        }
        return scores, diag

    def _evaluate_keep_gate(self, parent_scores: dict, cand_scores: dict) -> tuple[bool, str]:
        """Deterministic keep/revert gate balancing fidelity, smoothness, and family cohesion."""
        acc_delta = cand_scores["roundtrip_acc_pct"] - parent_scores["roundtrip_acc_pct"]
        coh_delta = cand_scores["cohesion_score"] - parent_scores["cohesion_score"]
        comp_delta = cand_scores["composite_score"] - parent_scores["composite_score"]
        inv_delta = cand_scores["inversions"] - parent_scores["inversions"]

        if inv_delta > 0:
            return False, f"REVERT: introduced {inv_delta} neutral-axis tone inversion(s)."
        if acc_delta < -0.60:
            return False, f"REVERT: round-trip accuracy dropped {acc_delta:+.2f}% (limit -0.60%)."
        if comp_delta >= 0.0:
            return True, f"KEEP: composite {comp_delta:+.2f} (acc {acc_delta:+.2f}%, cohesion {coh_delta:+.2f})."
        if inv_delta < 0 and acc_delta >= -0.45:
            return True, f"KEEP: eliminated {abs(inv_delta)} inversion(s) with acceptable acc delta ({acc_delta:+.2f}%)."
        if coh_delta >= 2.0 and acc_delta >= -0.45:
            return True, f"KEEP: strong cohesion gain ({coh_delta:+.2f}) with minor acc tradeoff ({acc_delta:+.2f}%)."
        return False, f"REVERT: composite regressed {comp_delta:+.2f} (acc {acc_delta:+.2f}%, cohesion {coh_delta:+.2f})."

    def _build_next_actions(self, diag: dict) -> list[dict]:
        actions: list[dict] = []
        if self.meta.get("is_monochrome"):
            if diag["neutral_axis"]["inversions"] > 0 or diag["smoothness"]["laplacian_p99"] > 0.045:
                actions.append({"tool": "apply_session_edit", "args": {"session_id": self.session_id, "edit": "smooth", "sigma": 0.65, "blend": 0.45}})
            if diag["neutral_axis"]["midtone_chroma"] > 0.025:
                actions.append({"tool": "apply_session_edit", "args": {"session_id": self.session_id, "edit": "clean_neutrals", "strength": 0.55}})
            actions.append({"tool": "render_qa_sheet", "args": {"session_id": self.session_id}})
            return actions

        # Prioritize sparse-hue measurement before blind editing
        for sector, info in list(self.meta.get("niche_frames", {}).items())[:3]:
            if info.get("pixel_pct", 0.0) >= 0.15:
                actions.append({
                    "tool": "measure_niche_color_error",
                    "args": {"session_id": self.session_id, "target_hue_deg": info["target_hue_deg"]},
                })
        if diag["outlier_sectors"] or diag["smoothness"]["laplacian_p99"] > 0.045 or diag["neutral_axis"]["inversions"] > 0:
            actions.append({
                "tool": "auto_polish_lut",
                "args": {"session_id": self.session_id, "strength": "balanced", "protect_skin": True},
            })
        actions.append({"tool": "render_qa_sheet", "args": {"session_id": self.session_id}})
        return actions

    @classmethod
    def create(
        cls,
        footage_paths: list[str],
        profile: str = "apple_log_2",
        look_name: str = "RELUT_Look",
        work_dir: str | None = None,
    ) -> "RelutSession":
        if not footage_paths:
            raise ValueError("footage_paths must contain at least one video or image path.")
        resolved_paths: list[str] = []
        for fp in footage_paths:
            p = Path(fp).resolve()
            if not p.exists():
                raise FileNotFoundError(f"Footage file not found: {fp}")
            resolved_paths.append(str(p))

        prof = get_log_profile(profile)
        slug = _slugify(look_name)
        sid = f"{slug}_{uuid.uuid4().hex[:6]}"
        sdir = Path(work_dir).resolve() if work_dir else (SESSIONS_ROOT / sid).resolve()
        (sdir / "versions").mkdir(parents=True, exist_ok=True)
        (sdir / "previews").mkdir(parents=True, exist_ok=True)

        meta = {
            "session_id": sid,
            "session_dir": str(sdir),
            "look_name": look_name,
            "slug": slug,
            "profile": prof.name,
            "profile_display": prof.display_name,
            "footage_paths": resolved_paths,
            "is_monochrome": False,
            "strong_hues": [],
            "sparse_hues": [],
            "absent_hues": [],
            "niche_frames": {},
            "current_version": None,
            "best_version": None,
            "versions": [],
            "final_cube_path": None,
        }
        (sdir / "session.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        cls._register_session(sid, sdir)
        return cls(sdir)

    @staticmethod
    def _registry_path() -> Path:
        return SESSIONS_ROOT / "_registry.json"

    @classmethod
    def _register_session(cls, session_id: str, session_dir: Path) -> None:
        SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)
        reg_p = cls._registry_path()
        data: dict[str, str] = {}
        if reg_p.exists():
            try:
                loaded = json.loads(reg_p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except json.JSONDecodeError:
                data = {}
        data[session_id] = str(session_dir.resolve())
        reg_p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, session_id: str) -> "RelutSession":
        # Allow passing either session_id (under SESSIONS_ROOT or registered custom work_dir) or full directory path
        p_direct = Path(session_id)
        if p_direct.is_dir() and (p_direct / "session.json").exists():
            return cls(p_direct)
        p_root = SESSIONS_ROOT / session_id
        if p_root.is_dir() and (p_root / "session.json").exists():
            return cls(p_root)
        reg_p = cls._registry_path()
        if reg_p.exists():
            try:
                reg = json.loads(reg_p.read_text(encoding="utf-8"))
                mapped = reg.get(session_id)
                if mapped:
                    p_mapped = Path(mapped)
                    if p_mapped.is_dir() and (p_mapped / "session.json").exists():
                        return cls(p_mapped)
            except json.JSONDecodeError:
                pass
        avail = sorted(d.name for d in SESSIONS_ROOT.iterdir() if d.is_dir() and (d / "session.json").exists()) if SESSIONS_ROOT.exists() else []
        raise FileNotFoundError(f"Session '{session_id}' not found. Available sessions: {avail}")

    def extract_and_diagnose(
        self,
        frames_per_clip: int = 18,
        max_width: int = 480,
        use_sprinkles: bool = True,
        max_samples: int = 120_000,
        irls_iters: int = 4,
    ) -> dict:
        """One-shot Phase 1–3: analyze footage hues, extract v0_base.cube, cache frames, diagnose & hunt niche frames."""
        paths = self.meta["footage_paths"]
        cov = analyze_footage_hue_distribution(paths, num_frames_per_clip=min(frames_per_clip, 24), max_width=320)
        self.meta["strong_hues"] = cov["strong_hues"]
        self.meta["sparse_hues"] = cov["sparse_hues"]
        self.meta["absent_hues"] = cov["absent_hues"]

        pipe = RelutPipeline(
            profile_name=self.meta["profile"],
            checkpoint_path=DEFAULT_CKPT if use_sprinkles else None,
            use_sprinkles=use_sprinkles,
        )
        pipe.solver.max_samples = max_samples
        pipe.solver.irls_iters = irls_iters

        # Sample & reconstruct per clip ONCE so all future iterations score instantaneously
        y_list: list[np.ndarray] = []
        x_list: list[np.ndarray] = []
        base_cube = self.versions_dir / "v0_base.cube"

        res = pipe.trace_multiple(
            graded_paths=paths,
            out_cube_path=base_cube,
            frames_per_clip=frames_per_clip,
            max_width=max_width,
            title=f"{self.meta['look_name']} ({self.meta['profile_display']})",
        )
        self.meta["is_monochrome"] = bool(res.is_monochrome)

        # Cache per-clip arrays at working resolution for instant re-scoring & niche measurement
        for fp in paths:
            fr, _, _ = sample_frames(fp, num_frames=min(frames_per_clip, 16), max_width=max_width, bit_depth=16)
            xh, _, _, _ = pipe.reconstructor.reconstruct(fr)
            y_list.append(fr)
            x_list.append(xh)
        self._save_cache(y_list, x_list)

        scores, diag = self._score_cube_cached(base_cube)

        # Automatically locate best frames for sparse/niche hues (+ greens & skin when color footage)
        niche_map: dict[str, dict] = {}
        if not self.meta["is_monochrome"]:
            hunt_sectors = list(dict.fromkeys([s for s in cov["sparse_hues"] if s in _SECTOR_NAME_TO_DEG][:4] + ["greens", "oranges"]))
            for sector in hunt_sectors:
                deg = _SECTOR_NAME_TO_DEG[sector]
                best_hit = None
                for fp in paths:
                    hit = find_frames_with_hue(fp, target_hue_deg=deg, hue_width_deg=32.0, max_scan_frames=24, top_k=1)
                    top = hit["best_frames"][0]
                    if best_hit is None or top["score"] > best_hit["score"]:
                        best_hit = {
                            "sector": sector,
                            "target_hue_deg": deg,
                            "footage_path": fp,
                            "frame_index": top["frame_index"],
                            "pixel_pct": top["pixel_pct"],
                            "score": top["score"],
                        }
                if best_hit is not None and best_hit["pixel_pct"] >= 0.05:
                    niche_map[sector] = best_hit
        self.meta["niche_frames"] = niche_map

        v0 = {
            "id": "v0_base",
            "parent": None,
            "action": "extract_base",
            "params": {"frames_per_clip": frames_per_clip, "max_width": max_width, "clips": len(paths)},
            "cube_path": str(base_cube),
            "scores": scores,
            "kept": True,
            "reason": "Base extracted LUT.",
        }
        self.meta["versions"] = [v0]
        self.meta["current_version"] = "v0_base"
        self.meta["best_version"] = "v0_base"
        self._save_meta()

        needs_polish = bool(diag["issues"] or cov["sparse_hues"] or cov["absent_hues"])
        return {
            "session_id": self.session_id,
            "verdict": "NEEDS_POLISH" if needs_polish else "GOOD_BASE",
            "summary": (
                f"Extracted v0_base ({scores['roundtrip_acc_pct']}% acc, cohesion {scores['cohesion_score']}/100, "
                f"{len(diag['outlier_sectors'])} outlier sector(s), {len(cov['sparse_hues'])} sparse hue(s))."
            ),
            "version": "v0_base",
            "cube_path": str(base_cube),
            "is_monochrome": self.meta["is_monochrome"],
            "gamut_coverage_pct": round(res.gamut_coverage_pct, 2),
            "scores": scores,
            "coverage": {
                "strong_hues": cov["strong_hues"],
                "sparse_hues": cov["sparse_hues"],
                "absent_hues": cov["absent_hues"],
            },
            "diagnosis": _compact_diag(diag),
            "niche_frames": niche_map,
            "next_actions": self._build_next_actions(diag),
        }

    def measure_niche_color(
        self,
        target_hue_deg: float = 120.0,
        hue_width_deg: float = 35.0,
        version: str | None = None,
        footage_path: str | None = None,
        frame_index: int | None = None,
    ) -> dict:
        """Compute exact hue/sat/luma error and a safe suggested_edit on the best frame containing target_hue_deg."""
        ver = self._resolve_version(version)
        lut = load_cube(ver["cube_path"])

        if footage_path is None or frame_index is None:
            # Reuse pre-indexed niche frame when available (avoids rescanning the entire video)
            cached_hit = None
            for info in self.meta.get("niche_frames", {}).values():
                d_h = abs(((float(info["target_hue_deg"]) - target_hue_deg + 180.0) % 360.0) - 180.0)
                if d_h <= 12.0:
                    if cached_hit is None or d_h < cached_hit[0]:
                        cached_hit = (d_h, info["footage_path"], int(info["frame_index"]))
            if cached_hit is not None:
                _, footage_path, frame_index = cached_hit
            else:
                best = None
                for fp in self.meta["footage_paths"]:
                    hit = find_frames_with_hue(fp, target_hue_deg=target_hue_deg, hue_width_deg=hue_width_deg, max_scan_frames=28, top_k=1)
                    top = hit["best_frames"][0]
                    if best is None or top["score"] > best[0]:
                        best = (top["score"], fp, top["frame_index"])
                if best is None:
                    raise ValueError("No footage available to inspect.")
                _, footage_path, frame_index = best

        pipe = RelutPipeline(profile_name=self.meta["profile"], use_sprinkles=False)
        fr, _, _ = sample_frames(footage_path, num_frames=1, max_width=480, bit_depth=16, frame_indices=[int(frame_index)])
        x_log, _, _, _ = pipe.reconstructor.reconstruct(fr)
        report = measure_hue_match(fr[0], x_log[0], lut, target_hue_deg=target_hue_deg, hue_width_deg=hue_width_deg)
        report.update({
            "session_id": self.session_id,
            "version": ver["id"],
            "footage_path": str(footage_path),
            "frame_index": int(frame_index),
        })
        if report["suggested_edit"] is not None:
            report["next_action"] = {
                "tool": "apply_session_edit",
                "args": {"session_id": self.session_id, "edit": "hue_region", **report["suggested_edit"]},
            }
        return report

    def apply_edit(
        self,
        edit: str,
        params: dict,
        parent: str | None = None,
        label: str | None = None,
        auto_keep_gate: bool = True,
    ) -> dict:
        """Apply a versioned edit, score instantaneously on cached frames, and enforce keep/revert gate."""
        p_ver = self._resolve_version(parent)
        p_cube = Path(p_ver["cube_path"])
        vid = self._next_version_id(label or edit)
        out_cube = self.versions_dir / f"{vid}.cube"

        if edit == "hue_region":
            edit_hue_region(p_cube, out_cube, **params)
        elif edit == "color_balance":
            edit_color_balance(p_cube, out_cube, **params)
        elif edit == "harmonize":
            anchors = params.pop("anchor_sectors", None)
            if anchors is None and self.meta.get("strong_hues"):
                anchors = [h for h in self.meta["strong_hues"] if h in _SECTOR_NAME_TO_DEG] or None
            harmonize_lut_family(p_cube, out_cube, anchor_sectors=anchors, **params)
        elif edit == "clean_neutrals":
            anchor_lut_neutral_axis(p_cube, out_cube, **params)
        elif edit == "smooth":
            smooth_lut_3d(p_cube, out_cube, **params)
        else:
            raise ValueError(f"Unsupported edit '{edit}'. Valid: hue_region, color_balance, harmonize, clean_neutrals, smooth")

        cand_scores, diag = self._score_cube_cached(out_cube)
        if auto_keep_gate:
            kept, reason = self._evaluate_keep_gate(p_ver["scores"], cand_scores)
        else:
            kept, reason = True, "KEEP: auto_keep_gate=False (manual creative override)."

        entry = {
            "id": vid,
            "parent": p_ver["id"],
            "action": edit,
            "params": params,
            "cube_path": str(out_cube),
            "scores": cand_scores,
            "kept": kept,
            "reason": reason,
        }
        self.meta["versions"].append(entry)
        if kept:
            self.meta["current_version"] = vid
            best_ver = self._resolve_version("best")
            if cand_scores["composite_score"] >= best_ver["scores"]["composite_score"]:
                self.meta["best_version"] = vid
        self._save_meta()

        return {
            "session_id": self.session_id,
            "version": vid,
            "parent": p_ver["id"],
            "verdict": "KEEP" if kept else "REVERT",
            "reason": reason,
            "current_version": self.meta["current_version"],
            "best_version": self.meta["best_version"],
            "scores": cand_scores,
            "deltas_vs_parent": {
                "roundtrip_acc_pct": round(cand_scores["roundtrip_acc_pct"] - p_ver["scores"]["roundtrip_acc_pct"], 2),
                "cohesion_score": round(cand_scores["cohesion_score"] - p_ver["scores"]["cohesion_score"], 2),
                "composite_score": round(cand_scores["composite_score"] - p_ver["scores"]["composite_score"], 2),
                "laplacian_p99": round(cand_scores["laplacian_p99"] - p_ver["scores"]["laplacian_p99"], 5),
            },
            "diagnosis": _compact_diag(diag),
        }

    def auto_polish(self, strength: str = "balanced", protect_skin: bool = True) -> dict:
        """Smart conditional polish pass (harmonize -> clean neutrals -> smooth) with automatic half-strength retry."""
        presets = {
            "gentle": {"harm": 0.35, "h_smooth": 0.15, "neut": 0.30, "s_sigma": 0.50, "s_blend": 0.30},
            "balanced": {"harm": 0.58, "h_smooth": 0.25, "neut": 0.45, "s_sigma": 0.65, "s_blend": 0.45},
            "strong": {"harm": 0.78, "h_smooth": 0.35, "neut": 0.60, "s_sigma": 0.80, "s_blend": 0.60},
        }
        if strength not in presets:
            raise ValueError(f"Invalid strength '{strength}'. Valid: gentle, balanced, strong")

        start_ver = self._resolve_version(None)
        start_scores, start_diag = self._score_cube_cached(Path(start_ver["cube_path"]))
        steps_log: list[dict] = []

        def _try_preset(mult: float) -> tuple[bool, dict]:
            cfg = presets[strength]
            curr_id = start_ver["id"]
            p_cube = Path(start_ver["cube_path"])
            vid = self._next_version_id(f"auto_{strength}")
            tmp_cube = self.versions_dir / f"{vid}.cube"
            shutil.copy2(p_cube, tmp_cube)
            applied: list[str] = []

            if not self.meta.get("is_monochrome") and (start_diag["outlier_sectors"] or self.meta.get("sparse_hues") or self.meta.get("absent_hues")):
                anchors = [h for h in self.meta.get("strong_hues", []) if h in _SECTOR_NAME_TO_DEG] or None
                harmonize_lut_family(
                    tmp_cube, tmp_cube,
                    strength=min(1.0, cfg["harm"] * mult),
                    protect_skin=protect_skin,
                    smooth_strength=min(1.0, cfg["h_smooth"] * mult),
                    anchor_sectors=anchors,
                )
                applied.append("harmonize")

            if start_diag["neutral_axis"]["midtone_chroma"] > 0.030:
                anchor_lut_neutral_axis(
                    tmp_cube, tmp_cube,
                    strength=min(1.0, cfg["neut"] * mult),
                    shadows_preserve=0.65,
                    highlights_preserve=0.65,
                )
                applied.append("clean_neutrals")

            if start_diag["neutral_axis"]["inversions"] > 0 or start_diag["smoothness"]["laplacian_p99"] > 0.042:
                smooth_lut_3d(
                    tmp_cube, tmp_cube,
                    sigma=cfg["s_sigma"],
                    blend=min(1.0, cfg["s_blend"] * mult),
                    preserve_endpoints=True,
                )
                applied.append("smooth")

            if not applied:
                tmp_cube.unlink(missing_ok=True)
                return False, {"id": curr_id, "applied": [], "reason": "No polish steps needed; LUT already clean."}

            cand_scores, cand_diag = self._score_cube_cached(tmp_cube)
            kept, reason = self._evaluate_keep_gate(start_scores, cand_scores)
            entry = {
                "id": vid,
                "parent": curr_id,
                "action": f"auto_polish_{strength}",
                "params": {"applied": applied, "multiplier": mult, "protect_skin": protect_skin},
                "cube_path": str(tmp_cube),
                "scores": cand_scores,
                "kept": kept,
                "reason": reason,
            }
            self.meta["versions"].append(entry)
            if kept:
                self.meta["current_version"] = vid
                best_ver = self._resolve_version("best")
                if cand_scores["composite_score"] >= best_ver["scores"]["composite_score"]:
                    self.meta["best_version"] = vid
            self._save_meta()
            return kept, {"entry": entry, "diag": cand_diag, "applied": applied}

        kept, outcome = _try_preset(1.0)
        steps_log.append(outcome.get("entry", {}).get("reason", outcome.get("reason", "")))
        if not kept and outcome.get("applied"):
            # Automatic gentler fallback pass (0.5x)
            kept, outcome = _try_preset(0.5)
            steps_log.append(outcome.get("entry", {}).get("reason", ""))

        final_ver = self._resolve_version(None)
        final_scores = final_ver["scores"]
        final_diag = outcome.get("diag", start_diag)
        return {
            "session_id": self.session_id,
            "verdict": "KEEP" if kept else ("CLEAN" if not outcome.get("applied") else "REVERT"),
            "current_version": self.meta["current_version"],
            "best_version": self.meta["best_version"],
            "steps_applied": outcome.get("applied", []),
            "attempts": steps_log,
            "scores": final_scores,
            "deltas_vs_start": {
                "roundtrip_acc_pct": round(final_scores["roundtrip_acc_pct"] - start_scores["roundtrip_acc_pct"], 2),
                "cohesion_score": round(final_scores["cohesion_score"] - start_scores["cohesion_score"], 2),
                "composite_score": round(final_scores["composite_score"] - start_scores["composite_score"], 2),
            },
            "diagnosis": _compact_diag(final_diag),
        }

    def rollback(self, version: str | None = None) -> dict:
        target = self._resolve_version(version or "best")
        self.meta["current_version"] = target["id"]
        self._save_meta()
        return {
            "session_id": self.session_id,
            "current_version": target["id"],
            "best_version": self.meta["best_version"],
            "scores": target["scores"],
        }

    def render_qa_sheet(
        self,
        version: str | None = None,
        compare_to: str = "base",
        panel_width: int = 360,
        max_rows: int = 4,
    ) -> dict:
        """Render one multi-row visual QA grid covering hero, niche color, skin, and secondary clip."""
        curr_ver = self._resolve_version(version)
        ref_ver = self._resolve_version(compare_to) if compare_to else None
        curr_lut = load_cube(curr_ver["cube_path"])
        ref_lut = load_cube(ref_ver["cube_path"]) if ref_ver else None
        pipe = RelutPipeline(profile_name=self.meta["profile"], use_sprinkles=False)

        rows_spec: list[dict] = []
        used_keys: set[tuple[str, int]] = set()

        def _add_row(fp: str, fidx: int, title: str, target_hue: float | None = None) -> None:
            if len(rows_spec) >= max_rows or (fp, fidx) in used_keys:
                return
            fr, _, _ = sample_frames(fp, num_frames=1, max_width=max(panel_width, 480), bit_depth=16, frame_indices=[fidx])
            xl, _, _, _ = pipe.reconstructor.reconstruct(fr)
            rows_spec.append({"graded": fr[0], "log": xl[0], "title": title, "target_hue_deg": target_hue})
            used_keys.add((fp, fidx))

        # Row 1: hero mid-frame of first clip
        fp0 = self.meta["footage_paths"][0]
        fr0, idx0, _ = sample_frames(fp0, num_frames=3, max_width=320, bit_depth=8)
        _add_row(fp0, idx0[len(idx0) // 2], f"Hero ({Path(fp0).name[:18]})")

        # Row 2 & 3: top niche color + skin (if color footage)
        for key in list(self.meta.get("niche_frames", {}).keys()):
            info = self.meta["niche_frames"][key]
            _add_row(
                info["footage_path"],
                int(info["frame_index"]),
                f"{key.title()} ({info['pixel_pct']:.1f}%)",
                target_hue=info["target_hue_deg"],
            )

        # Row 4: secondary clip hero if room remains
        for fp_extra in self.meta["footage_paths"][1:]:
            if len(rows_spec) >= max_rows:
                break
            _, idx_e, _ = sample_frames(fp_extra, num_frames=3, max_width=320, bit_depth=8)
            _add_row(fp_extra, idx_e[len(idx_e) // 2], f"Clip ({Path(fp_extra).name[:18]})")

        out_png = self.previews_dir / f"qa_{curr_ver['id']}.png"
        sheet = render_multi_row_contact_sheet(
            rows_spec=rows_spec,
            curr_lut=curr_lut,
            curr_label=curr_ver["id"],
            out_image_path=out_png,
            ref_lut=ref_lut,
            ref_label=ref_ver["id"] if ref_ver else "Base",
            panel_width=panel_width,
        )
        sheet["session_id"] = self.session_id
        sheet["version"] = curr_ver["id"]
        sheet["compared_to"] = ref_ver["id"] if ref_ver else None
        return sheet

    def history(self) -> dict:
        return {
            "session_id": self.session_id,
            "look_name": self.meta["look_name"],
            "profile": self.meta["profile"],
            "current_version": self.meta["current_version"],
            "best_version": self.meta["best_version"],
            "versions": [
                {
                    "id": v["id"],
                    "parent": v["parent"],
                    "action": v["action"],
                    "kept": v["kept"],
                    "composite_score": v["scores"]["composite_score"],
                    "roundtrip_acc_pct": v["scores"]["roundtrip_acc_pct"],
                    "cohesion_score": v["scores"]["cohesion_score"],
                    "reason": v["reason"],
                }
                for v in self.meta["versions"]
            ],
        }

    def finalize(self, out_path: str | None = None, version: str | None = None, title: str | None = None) -> dict:
        """Export the winning .cube LUT with clean metadata, final QA contact sheet, and before->after table."""
        win = self._resolve_version(version or "best")
        base = self._resolve_version("base")
        lut = load_cube(win["cube_path"])

        if out_path is None:
            dest = self.dir / f"{self.meta['slug']}__{self.meta['profile']}.cube"
        else:
            dest = Path(out_path).resolve()

        final_title = title or f"{self.meta['look_name']} ({self.meta['profile_display']})"
        comments = (
            f"Profile: {self.meta['profile_display']}",
            f"Clips pooled: {len(self.meta['footage_paths'])}",
            f"Round-trip accuracy: {win['scores']['roundtrip_acc_pct']:.2f}%",
            f"Cohesion score: {win['scores']['cohesion_score']:.2f}/100",
            f"Composite score: {win['scores']['composite_score']:.2f}/100",
        )
        save_cube(dest, lut.table, title=final_title, comments=comments, domain_min=lut.domain_min, domain_max=lut.domain_max)
        self.meta["final_cube_path"] = str(dest)
        self._save_meta()

        # Reuse existing QA sheet when it already reflects the winning version
        existing_qa = self.previews_dir / f"qa_{win['id']}.png"
        if existing_qa.exists() and existing_qa.stat().st_mtime >= Path(win["cube_path"]).stat().st_mtime:
            qa_path = str(existing_qa)
        else:
            qa = self.render_qa_sheet(version=win["id"], compare_to="base")
            qa_path = qa["contact_sheet_path"]
        diff_vs_base = compare_luts(base["cube_path"], dest)

        packet = {
            "session_id": self.session_id,
            "final_cube_path": str(dest),
            "winning_version": win["id"],
            "profile": self.meta["profile"],
            "before_base": base["scores"],
            "after_final": win["scores"],
            "delta_vs_base": {
                "roundtrip_acc_pct": round(win["scores"]["roundtrip_acc_pct"] - base["scores"]["roundtrip_acc_pct"], 2),
                "cohesion_score": round(win["scores"]["cohesion_score"] - base["scores"]["cohesion_score"], 2),
                "composite_score": round(win["scores"]["composite_score"] - base["scores"]["composite_score"], 2),
                "delta_e_2000_shift": diff_vs_base["delta_e_2000_mean"],
            },
            "qa_contact_sheet": qa_path,
            "iterations_run": len(self.meta["versions"]),
        }
        (dest.with_suffix(".report.json")).write_text(json.dumps(packet, indent=2), encoding="utf-8")
        return packet
