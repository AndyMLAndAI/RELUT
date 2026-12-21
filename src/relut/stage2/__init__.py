"""Stage 2: Deterministic parametric prior and sparse tetrahedral LUT solver."""

from relut.stage2.prior import fit_canonical_forward_prior
from relut.stage2.solver import LutSolveResult, TetrahedralLUTSolver

__all__ = ["LutSolveResult", "TetrahedralLUTSolver", "fit_canonical_forward_prior"]
