"""Extensible camera Log profile registry and CIE/Rec.709 color science."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np

# Standard ITU-R BT.709 / sRGB D65 XYZ matrices
XYZ_TO_REC709 = np.array(
    [
        [3.24096994, -1.53738318, -0.49861076],
        [-0.96924364, 1.87596750, 0.04155506],
        [0.05563008, -0.20397696, 1.05697151],
    ],
    dtype=np.float64,
)

REC709_TO_XYZ = np.linalg.inv(XYZ_TO_REC709)
D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)


def primaries_to_xyz_matrix(
    primaries_xy: np.ndarray,
    white_xy: tuple[float, float] = (0.3127, 0.3290),
) -> np.ndarray:
    """Derive 3x3 linear RGB -> CIE XYZ matrix from CIE 1931 xy primaries and white point."""
    rx, ry = primaries_xy[0]
    gx, gy = primaries_xy[1]
    bx, by = primaries_xy[2]
    wx, wy = white_xy
    if any(abs(v) < 1e-9 for v in (ry, gy, by, wy)):
        raise ValueError("Chromaticity y coordinate must be non-zero")
    m = np.array(
        [
            [rx / ry, gx / gy, bx / by],
            [1.0, 1.0, 1.0],
            [(1.0 - rx - ry) / ry, (1.0 - gx - gy) / gy, (1.0 - bx - by) / by],
        ],
        dtype=np.float64,
    )
    w = np.array([wx / wy, 1.0, (1.0 - wx - wy) / wy], dtype=np.float64)
    scale = np.linalg.solve(m, w)
    return m * scale[None, :]


def linear_to_rec709_oetf(lin: np.ndarray) -> np.ndarray:
    """ITU-R BT.709 OETF mapping linear [0, 1] -> display-referred [0, 1]."""
    x = np.clip(lin, 0.0, 1.0)
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.power(np.maximum(x, 0.0), 0.45) - 0.099)


def rec709_eotf_to_linear(encoded: np.ndarray) -> np.ndarray:
    """Exact inverse of ITU-R BT.709 OETF mapping [0, 1] -> linear [0, 1]."""
    y = np.clip(encoded, 0.0, 1.0)
    return np.where(y < 0.081, y / 4.5, np.power(np.maximum((y + 0.099) / 1.099, 0.0), 1.0 / 0.45))


def compress_highlight_shoulder(
    lin: np.ndarray,
    knee: float = 0.78,
    max_in: float = 12.0,
) -> np.ndarray:
    """C1-smooth rational highlight compression mapping [0, max_in] -> [0, 1]."""
    if not (0.0 < knee < 1.0):
        raise ValueError(f"knee must be strictly in (0, 1), got {knee}")
    lin = np.maximum(lin, 0.0)
    c = 1.0 - knee
    t_max = max(max_in - knee, c + 1e-4)
    k = (1.0 / c) - (1.0 / t_max)

    # Apply proportionally to max RGB channel to preserve highlight hue ratios
    peak = np.max(lin, axis=-1, keepdims=True)
    excess = np.maximum(peak - knee, 0.0)
    compressed_peak = np.where(
        peak <= knee,
        peak,
        knee + excess / (1.0 + k * excess),
    )
    scale = np.where(peak > 1e-8, compressed_peak / np.maximum(peak, 1e-8), 1.0)
    return np.clip(lin * scale, 0.0, 1.0)


def expand_highlight_shoulder(
    lin_compressed: np.ndarray,
    knee: float = 0.78,
    max_out: float = 12.0,
) -> np.ndarray:
    """Exact C1 analytical inverse of compress_highlight_shoulder."""
    if not (0.0 < knee < 1.0):
        raise ValueError(f"knee must be strictly in (0, 1), got {knee}")
    lin_c = np.clip(lin_compressed, 0.0, 1.0)
    c = 1.0 - knee
    t_max = max(max_out - knee, c + 1e-4)
    k = (1.0 / c) - (1.0 / t_max)

    peak = np.max(lin_c, axis=-1, keepdims=True)
    d = np.clip(peak - knee, 0.0, c - 1e-5)
    expanded_peak = np.where(
        peak <= knee,
        peak,
        knee + d / np.maximum(1.0 - k * d, 1e-4),
    )
    scale = np.where(peak > 1e-8, expanded_peak / np.maximum(peak, 1e-8), 1.0)
    return lin_c * scale


@dataclass(frozen=True)
class ProfileInfo:
    name: str
    display_name: str
    gamut_name: str
    supported: bool


class LogProfile(ABC):
    """Base interface for camera Log encoding profiles."""

    name: str
    display_name: str
    gamut_name: str
    primaries_xy: np.ndarray
    white_xy: tuple[float, float] = (0.3127, 0.3290)
    default_max_linear: float = 2.4
    default_display_gain: float = 1.24

    def __init__(self) -> None:
        self._to_xyz = primaries_to_xyz_matrix(self.primaries_xy, self.white_xy)
        self._from_xyz = np.linalg.inv(self._to_xyz)
        self._to_rec709 = XYZ_TO_REC709 @ self._to_xyz
        self._from_rec709 = np.linalg.inv(self._to_rec709)

    @abstractmethod
    def log_to_linear(self, p: np.ndarray) -> np.ndarray:
        """Convert normalized Log signal [0, 1] -> scene-linear RGB in profile gamut."""

    @abstractmethod
    def linear_to_log(self, r: np.ndarray) -> np.ndarray:
        """Convert scene-linear RGB in profile gamut -> normalized Log signal [0, 1]."""

    def linear_to_xyz_matrix(self) -> np.ndarray:
        return self._to_xyz.copy()

    def linear_to_rec709_matrix(self) -> np.ndarray:
        return self._to_rec709.copy()

    def rec709_to_linear_matrix(self) -> np.ndarray:
        return self._from_rec709.copy()

    def to_linear_rec709(self, p: np.ndarray) -> np.ndarray:
        lin_native = self.log_to_linear(p)
        return lin_native @ self._to_rec709.T

    def from_linear_rec709(self, lin_709: np.ndarray) -> np.ndarray:
        lin_native = lin_709 @ self._from_rec709.T
        return np.clip(self.linear_to_log(lin_native), 0.0, 1.0)

    def to_canonical_rec709(
        self,
        p: np.ndarray,
        shoulder_knee: float = 0.90,
        max_linear: float | None = None,
        display_gain: float | None = None,
    ) -> np.ndarray:
        """Canonical technical transform Log -> Rec.709 with smooth highlight rolloff."""
        gain = display_gain if display_gain is not None else self.default_display_gain
        max_in = max_linear if max_linear is not None else self.default_max_linear
        lin_709 = self.to_linear_rec709(p) * gain
        lin_comp = compress_highlight_shoulder(
            lin_709,
            knee=shoulder_knee,
            max_in=max_in,
        )
        return linear_to_rec709_oetf(lin_comp)

    def from_canonical_rec709(
        self,
        y_709: np.ndarray,
        shoulder_knee: float = 0.90,
        max_linear: float | None = None,
        display_gain: float | None = None,
    ) -> np.ndarray:
        """Exact analytical inverse of to_canonical_rec709."""
        gain = display_gain if display_gain is not None else self.default_display_gain
        if gain <= 0.0:
            raise ValueError(f"display_gain must be > 0, got {gain}")
        max_out = max_linear if max_linear is not None else self.default_max_linear
        lin_comp = rec709_eotf_to_linear(y_709)
        lin_709 = expand_highlight_shoulder(
            lin_comp,
            knee=shoulder_knee,
            max_out=max_out,
        ) / gain
        return self.from_linear_rec709(lin_709)


class AppleLogProfile(LogProfile):
    """Apple Log profile (Apple Log curve + ITU-R BT.2020 primaries, e.g. iPhone 15/16 Pro)."""

    name = "apple_log"
    display_name = "Apple Log (BT.2020)"
    gamut_name = "BT.2020"
    primaries_xy = np.array(
        [
            [0.708, 0.292],
            [0.170, 0.797],
            [0.131, 0.046],
        ],
        dtype=np.float64,
    )
    white_xy = (0.3127, 0.3290)
    default_max_linear = 2.4
    default_display_gain = 1.24

    # Apple Log curve constants (Apple Log Profile specification)
    R0 = -0.05641088
    Rt = 0.01
    GAMMA = 0.08550479
    BETA = 0.00964052
    DELTA = 0.69336945
    C = 47.28711236
    Pt = C * (Rt - R0) ** 2

    def log_to_linear(self, p: np.ndarray) -> np.ndarray:
        p_arr = np.asarray(p, dtype=np.float64)
        out = np.empty_like(p_arr)
        mask_log = p_arr >= self.Pt
        out[mask_log] = np.power(2.0, (p_arr[mask_log] - self.DELTA) / self.GAMMA) - self.BETA
        out[~mask_log] = np.sqrt(np.maximum(p_arr[~mask_log], 0.0) / self.C) + self.R0
        return out

    def linear_to_log(self, r: np.ndarray) -> np.ndarray:
        r_arr = np.asarray(r, dtype=np.float64)
        out = np.zeros_like(r_arr)
        mask_log = r_arr >= self.Rt
        mask_para = (r_arr >= self.R0) & (~mask_log)
        out[mask_log] = self.GAMMA * np.log2(r_arr[mask_log] + self.BETA) + self.DELTA
        out[mask_para] = self.C * np.square(r_arr[mask_para] - self.R0)
        return np.clip(out, 0.0, 1.0)


class AppleLog2Profile(AppleLogProfile):
    """Apple Log 2 profile (Apple Log curve + Apple Wide Gamut primaries)."""

    name = "apple_log_2"
    display_name = "Apple Log 2 (Apple Wide Gamut)"
    gamut_name = "Apple Wide Gamut"
    primaries_xy = np.array(
        [
            [0.725, 0.301],
            [0.221, 0.814],
            [0.068, -0.076],
        ],
        dtype=np.float64,
    )


class Rec709Profile(LogProfile):
    """Display-referred Rec.709 profile for extracting creative Rec.709 -> Rec.709 look LUTs."""

    name = "rec709"
    display_name = "Rec.709 (Display-Referred Look LUT)"
    gamut_name = "Rec.709"
    primaries_xy = np.array(
        [
            [0.640, 0.330],
            [0.300, 0.600],
            [0.150, 0.060],
        ],
        dtype=np.float64,
    )
    white_xy = (0.3127, 0.3290)
    default_max_linear = 1.0
    default_display_gain = 1.0

    def log_to_linear(self, p: np.ndarray) -> np.ndarray:
        return rec709_eotf_to_linear(p)

    def linear_to_log(self, r: np.ndarray) -> np.ndarray:
        return linear_to_rec709_oetf(r)

    def to_canonical_rec709(
        self,
        p: np.ndarray,
        shoulder_knee: float = 0.90,
        max_linear: float | None = None,
        display_gain: float | None = None,
    ) -> np.ndarray:
        return np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)

    def from_canonical_rec709(
        self,
        y_709: np.ndarray,
        shoulder_knee: float = 0.90,
        max_linear: float | None = None,
        display_gain: float | None = None,
    ) -> np.ndarray:
        return np.clip(np.asarray(y_709, dtype=np.float64), 0.0, 1.0)


LOG_PROFILE_REGISTRY: dict[str, type[LogProfile]] = {
    "apple_log_2": AppleLog2Profile,
    "apple_log": AppleLogProfile,
    "rec709": Rec709Profile,
}

PROFILE_ALIASES: dict[str, str] = {
    "applelog2": "apple_log_2",
    "apple-log-2": "apple_log_2",
    "apple log 2": "apple_log_2",
    "awg": "apple_log_2",
    "applelog": "apple_log",
    "apple-log": "apple_log",
    "apple log": "apple_log",
    "apple_log_1": "apple_log",
    "applelog1": "apple_log",
    "rec_709": "rec709",
    "rec-709": "rec709",
    "rec 709": "rec709",
    "rec.709": "rec709",
    "bt709": "rec709",
    "bt.709": "rec709",
    "709": "rec709",
    "srgb": "rec709",
}

PLANNED_PROFILES: tuple[ProfileInfo, ...] = (
    ProfileInfo("apple_log_2", "Apple Log 2 (Apple Wide Gamut)", "Apple Wide Gamut", True),
    ProfileInfo("apple_log", "Apple Log (BT.2020)", "BT.2020", True),
    ProfileInfo("rec709", "Rec.709 (Display-Referred Look LUT)", "Rec.709", True),
    ProfileInfo("sony_slog3", "Sony S-Log3 (S-Gamut3.Cine) [Coming Soon]", "S-Gamut3.Cine", False),
    ProfileInfo("arri_logc4", "ARRI LogC4 (AWG4) [Coming Soon]", "ARRI Wide Gamut 4", False),
    ProfileInfo("canon_clog2", "Canon Log 2 (Cinema Gamut) [Coming Soon]", "Cinema Gamut", False),
    ProfileInfo("panasonic_vlog", "Panasonic V-Log (V-Gamut) [Coming Soon]", "V-Gamut", False),
)


def get_log_profile(name: str = "apple_log_2") -> LogProfile:
    key = name.lower().strip()
    key = PROFILE_ALIASES.get(key, key)
    if key not in LOG_PROFILE_REGISTRY:
        available = ", ".join(sorted(LOG_PROFILE_REGISTRY))
        raise ValueError(f"Unsupported Log profile '{name}'. Available: {available}")
    return LOG_PROFILE_REGISTRY[key]()


def list_log_profiles() -> list[ProfileInfo]:
    return list(PLANNED_PROFILES)


def rgb709_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert display-referred Rec.709 RGB [0, 1] -> CIE L*a*b* (D65)."""
    lin = rec709_eotf_to_linear(rgb)
    xyz = lin @ REC709_TO_XYZ.T
    xyz_n = xyz / D65_WHITE_XYZ

    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > epsilon, np.cbrt(np.maximum(xyz_n, 0.0)), (kappa * xyz_n + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e_2000(rgb1: np.ndarray, rgb2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 perceptual color difference on Rec.709 RGB [0, 1]."""
    lab1 = rgb709_to_lab(rgb1)
    lab2 = rgb709_to_lab(rgb2)

    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = np.power(c_bar, 7.0)
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))

    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)

    def _atan2_deg(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        deg = np.degrees(np.arctan2(y, x))
        return np.where(deg < 0.0, deg + 360.0, deg)

    h1p = np.where((c1p == 0.0), 0.0, _atan2_deg(b1, a1p))
    h2p = np.where((c2p == 0.0), 0.0, _atan2_deg(b2, a2p))

    dLp = L2 - L1
    dCp = c2p - c1p

    dhp_raw = h2p - h1p
    c_prod = c1p * c2p
    dhp = np.where(
        c_prod == 0.0,
        0.0,
        np.where(
            np.abs(dhp_raw) <= 180.0,
            dhp_raw,
            np.where(dhp_raw > 180.0, dhp_raw - 360.0, dhp_raw + 360.0),
        ),
    )
    dHp = 2.0 * np.sqrt(c_prod) * np.sin(np.radians(0.5 * dhp))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (c1p + c2p)

    h_sum = h1p + h2p
    h_bar_p = np.where(
        c_prod == 0.0,
        h_sum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-np.square((h_bar_p - 275.0) / 25.0))
    C_bar_p7 = np.power(C_bar_p, 7.0)
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0**7))

    L_term = np.square(L_bar_p - 50.0)
    S_L = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    tL = dLp / S_L
    tC = dCp / S_C
    tH = dHp / S_H
    return np.sqrt(np.maximum(np.square(tL) + np.square(tC) + np.square(tH) + R_T * tC * tH, 0.0))
