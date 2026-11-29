"""Find solvent blends whose properties match a target within a tolerance.

Properties are divided by their tolerance, so the tolerance box becomes |residual| <= 1 for every
property and the loss ||residual||^2 weights each property by 1 / tolerance.

Typical use:
    problem = Problem(names, solvent_matrix, target, tolerance)
    if is_feasible(problem):
        best = find_optimal_blend(problem, enforce_box=True)
    pairs = find_pair_blends(problem)
    triples = find_triple_blends(problem, pairs)
"""
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from solvers import (
    BOX_SLACK,
    hull_check_lp,
    optimal_pairs,
    optimal_pairs_box,
    reduce_support,
    solve_qp,
    solve_qp_box,
)


@dataclass(frozen=True, eq=False)
class Problem:
    names: list
    solvent_matrix: np.ndarray  # (n_solvents, 3), Each row delta_D, delta_P, delta_H
    target: np.ndarray          # (3,), delta_D, delta_P, delta_H of target
    tolerance: np.ndarray       # (3,), strictly positive
    scaled_solvents: np.ndarray = field(init=False)
    scaled_target: np.ndarray = field(init=False)

    def __post_init__(self):
        matrix = np.asarray(self.solvent_matrix, dtype=float)
        target = np.asarray(self.target, dtype=float)
        tolerance = np.asarray(self.tolerance, dtype=float)

        if tolerance.shape != (3,):
            raise ValueError("tolerance must be 3-dimensional vector.")
        if target.shape != (3,):
            raise ValueError("target must be 3-dimensional vector.")
        if matrix.ndim != 2 or matrix.shape[1] != 3:
            raise ValueError("solvent_matrix must be (n_solvents, 3).")
        if len(self.names) != len(matrix):
            raise ValueError("Need one name per solvent.")
        if np.isnan(matrix).any() or np.isnan(target).any() or np.isnan(tolerance).any():
            raise ValueError("Inputs must not contain NaN.")
        if (tolerance <= 0).any():
            raise ValueError("Tolerances must be greater than zero.")

        object.__setattr__(self, "solvent_matrix", matrix)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "tolerance", tolerance)
        object.__setattr__(self, "scaled_solvents", matrix / tolerance)
        object.__setattr__(self, "scaled_target", target / tolerance)

    @property
    def n_solvents(self):
        return len(self.solvent_matrix)


@dataclass(frozen=True, eq=False)
class Blend:
    indices: tuple            # solvents used (row numbers of the solvent matrix)
    weights: np.ndarray       # fraction of each solvent in `indices`, sums to 1
    properties: np.ndarray    # blended properties, original units
    loss: float               # squared tolerance-scaled distance from the target
    R_a: float                # sqrt(4(delta_D_blend - delta_D_target)^2 + (delta_P_blend - delta_P_target)^2 + (delta_H_blend - delta_H_target)^2)
    in_tolerance: bool | None


def _make_blend(problem, indices, weights):
    scaled_point = weights @ problem.scaled_solvents[list(indices)]
    scaled_residual = scaled_point - problem.scaled_target

    fitted_point = scaled_point * problem.tolerance
    residual = fitted_point - problem.target
    R_a = np.sqrt(np.array([4, 1, 1]) @ (residual**2))
    return Blend(
        indices=tuple(int(i) for i in indices),
        weights=weights,
        properties=fitted_point,
        loss=float(scaled_residual @ scaled_residual),
        R_a=float(R_a),
        in_tolerance=bool(np.max(np.abs(scaled_residual)) <= 1 + BOX_SLACK)
    )


# --- Public API ---

def find_hull_blend(problem: Problem) -> Blend | None:
    """A blend that hits the target exactly, or None if the target is outside the convex hull."""
    A, t = problem.scaled_solvents, problem.scaled_target
    weights = hull_check_lp(A, t)
    if weights is None:
        return None
    weights = reduce_support(A, weights)
    support = np.flatnonzero(weights > 0)
    return _make_blend(problem, support, weights[support])


def find_optimal(problem):
    """Find optimal blend ignoring tolerance box."""
    A, t = problem.scaled_solvents, problem.scaled_target
    weights = solve_qp(A, t)
    weights = reduce_support(A, weights)
    support = np.flatnonzero(weights > 0)
    return _make_blend(problem, support, weights[support])


def find_optimal_box(problem):
    """Find optimal blend inside the tolerance box."""
    A, t = problem.scaled_solvents, problem.scaled_target
    try:
        weights = solve_qp_box(A, t)
    except ValueError:
        return None
    weights = reduce_support(A, weights)
    support = np.flatnonzero(weights > 0)
    return _make_blend(problem, support, weights[support])


def find_single_blends(problem):
    """Return a list of Blend objects for every solvent on its own, sorted by loss, lowest first."""
    blend_list = [_make_blend(problem, (i,), np.ones(1)) for i in range(problem.n_solvents)]
    blend_list.sort(key=lambda blend: blend.loss)
    return blend_list


def find_pair_blends(problem):
    """Return a list of Blend objects for every pair of solvents, optimised to minimise
    |residual|^2"""
    A, t = problem.scaled_solvents, problem.scaled_target
    if problem.n_solvents < 2:
        raise ValueError("Need at least 2 solvents to find pair blends.")
    
    w_closest, i, j = optimal_pairs(A, t)
    blend_list = []
    for k in range(len(w_closest)):
        blend = _make_blend(
            problem,
            (i[k], j[k]),
            np.array([w_closest[k], 1 - w_closest[k]])
        )
        blend_list.append(blend)
    blend_list.sort(key=lambda blend: blend.loss)
    return blend_list


def find_pair_blends_box(problem):
    """Return a list of Blend objects for every pair of solvents, optimised to minimise
    |residual|^2, and inside the tolerance box."""
    A, t = problem.scaled_solvents, problem.scaled_target
    if problem.n_solvents < 2:
        raise ValueError("Need at least 2 solvents to find pair blends.")
    
    result = optimal_pairs_box(A, t)
    if result is None:
        return []
    
    w_closest_box, i, j = result
    blend_list = []
    for k in range(len(w_closest_box)):
        if np.isnan(w_closest_box[k]):
            continue
        blend = _make_blend(
            problem,
            (i[k], j[k]),
            np.array([w_closest_box[k], 1 - w_closest_box[k]])
        )
        blend_list.append(blend)
    blend_list.sort(key=lambda blend: blend.loss)
    return blend_list


def find_triple_blends(problem, boxed=False):
    """Optimise every triple of solvents to minimise |residual|^2.

    Args:
        problem: The Problem to solve.
        boxed: If True, also find the optimum inside the tolerance box for every triple that
            can reach it.

    Returns:
        (blends, box_blends), each a list of Blend objects sorted by loss, lowest first.
        blends has one entry per triple, ignoring the tolerance box. box_blends has one entry
        per triple with a blend inside the box, or is None if boxed is False.

        Weights can be zero, so the optimum of a triple may use only one or two of its solvents.

    Raises:
        ValueError: If there are fewer than 3 solvents.
        RuntimeError: If a QP solve fails.
    """
    A, t = problem.scaled_solvents, problem.scaled_target
    if problem.n_solvents < 3:
        raise ValueError("Need at least 3 solvents to find triple blends.")

    triples = np.array(list(combinations(range(problem.n_solvents), 3)))
    blend_list = [_make_blend(problem, triple, solve_qp(A[triple], t)) for triple in triples]

    box_list = None
    if boxed:
        # A triple can't reach the box if all three of its solvents are beyond the same side of the box
        corners = A[triples]
        can_reach_box = (
            (corners.min(axis=1) <= t + 1 + BOX_SLACK) & (corners.max(axis=1) >= t - 1 - BOX_SLACK)
        ).all(axis=1)

        box_list = []
        for k in np.flatnonzero(can_reach_box):
            triple, blend = triples[k], blend_list[k]  # blend_list is still in the order of triples
            if np.all(np.abs(blend.weights @ A[triple] - t) <= 1 + BOX_SLACK):
                box_list.append(blend)  # the unboxed optimum is already inside the box
                continue
            try:
                weights = solve_qp_box(A[triple], t)
            except ValueError:  # no blend of this triple is inside the box
                continue
            box_list.append(_make_blend(problem, triple, weights))
        box_list.sort(key=lambda blend: blend.loss)

    blend_list.sort(key=lambda blend: blend.loss)
    return blend_list, box_list
