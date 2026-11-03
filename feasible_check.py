from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

INFEASIBLE_STATUS = 2  # scipy.optimize.linprog status code for "problem is infeasible"


@dataclass
class Blend:
    weights: np.ndarray     # fraction of each solvent, sums to 1
    properties: np.ndarray  # blended property vector (solvent_matrix.T @ weights)


class SolventOptimiser:
    def __init__(self, solvent_matrix, target, tolerance):
        """solvent_matrix: (n_solvents, n_properties); target, tolerance: (n_properties,)."""
        self.solvent_matrix = np.asarray(solvent_matrix, dtype=float)
        self.target = np.asarray(target, dtype=float)
        self.tolerance = np.asarray(tolerance, dtype=float)

        n_properties = self.solvent_matrix.shape[1] if self.solvent_matrix.ndim == 2 else None
        if self.target.shape != (n_properties,) or self.tolerance.shape != (n_properties,):
            raise ValueError(
                f"solvent_matrix must be 2D with one column per property, and target and tolerance must have "
                f"shape ({n_properties},); got {self.solvent_matrix.shape}, {self.target.shape}, {self.tolerance.shape}."
            )
        if np.isnan(self.solvent_matrix).any() or np.isnan(self.target).any() or np.isnan(self.tolerance).any():
            raise ValueError("Inputs must not contain NaN.")
        if (self.tolerance < 0).any():
            raise ValueError("Tolerances must be non-negative.")

    def solve_feasible(self):
        """Return a Blend within tolerance of the target, or None if no such blend exists."""
        n_solvents = self.solvent_matrix.shape[0]
        res = linprog(
            np.zeros(n_solvents),  # 0 objective function (we just want to check feasibility)
            # tolerance bounding box of target vector: |solvent_matrix.T @ w - target| <= tolerance
            A_ub=np.hstack([-self.solvent_matrix, self.solvent_matrix]).T,
            b_ub=np.r_[self.tolerance - self.target, self.tolerance + self.target],
            # weights sum to 1 (and are non-negative via bounds): a convex combination
            A_eq=np.ones((1, n_solvents)), b_eq=np.array([1]),
            bounds=(0, None),
            method='highs-ds'
        )

        if res.status == INFEASIBLE_STATUS:
            return None
        if not res.success:
            raise RuntimeError(f"Solver failed: {res.message}")
        return Blend(weights=res.x, properties=self.solvent_matrix.T @ res.x)
