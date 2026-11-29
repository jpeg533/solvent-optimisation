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
from scipy.optimize import linprog, minimize

WEIGHT_EPS = 1e-9  # weights at or below this count as zero
BOX_SLACK = 1e-6   # numerical slack when testing |residual| <= 1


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


# --- Solvers on a subset of solvents. B is (k, n_properties) scaled solvents, t the scaled target. ---

def _check_points_and_target(A: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate A and t and return them as arrays, with A promoted to shape (n, d).

    Args:
        A: Array of shape (n, d), or of shape (d,) which is treated as a single row.
        t: Array of shape (d,).

    Returns:
        (A, t) as numpy arrays, with A of shape (n, d) and t of shape (d,).

    Raises:
        ValueError: If A is not 1- or 2-dimensional, t is not 1-dimensional, or
            the length of t differs from the number of columns of A.
    """
    A = np.asarray(A)
    t = np.asarray(t)
    if A.ndim == 1:  # a single vector
        A = A[np.newaxis, :]
    if A.ndim != 2:
        raise ValueError(f"A must be 1- or 2-dimensional, got {A.ndim} dimension(s)")
    if t.ndim != 1:
        raise ValueError(f"t must be a 1-dimensional vector, got {t.ndim} dimension(s)")
    if t.shape[0] != A.shape[1]:
        raise ValueError(
            f"t has length {t.shape[0]} but the rows of A have dimension {A.shape[1]}"
        )
    return A, t


def _hull_check_lp(A: np.ndarray, t: np.ndarray) -> np.ndarray | None:
    """Check whether t lies in the convex hull of the rows of A (boundary included).

    Args:
        A: Array of shape (n, d); the n vectors each of dimension d, one per row. A
            1-dimensional array of shape (d,) is treated as a single point
            (n = 1), whose hull is that point, so the check reduces to t == A.
        t: Array of shape (d,); the point to test.

    Returns:
        None if t is not in the convex hull. Otherwise, w, an array of shape (n,)
        of non-negative weights summing to 1 with ``A.T @ w == t``.

    Raises:
        ValueError: If A is not 1- or 2-dimensional, t is not 1-dimensional, or
            the length of t differs from the number of columns of A.
        RuntimeError: If the LP solver fails for a reason other than infeasibility.
    """
    A, t = _check_points_and_target(A, t)
    n = len(A)
    res = linprog(
        np.zeros(n),
        A_eq=np.vstack([A.T, np.ones(n)]), b_eq=np.r_[t, 1],
        bounds=(0, None), method="highs",
    )
    if res.status == 2:  # infeasible
        return None
    if not res.success:
        raise RuntimeError(f"Solver failed: {res.message}")
    return res.x


def _box_lp(A: np.ndarray, t: np.ndarray) -> np.ndarray | None:
    """Find any convex combination of the rows of A that lies inside a box around t.

    The box is |A.T @ w - t| <= 1, elementwise.

    Args:
        A: Array of shape (n, d); the n vectors each of dimension d, one per row. A
            1-dimensional array of shape (d,) is treated as a single vector (n = 1).
        t: Array of shape (d,); the centre of the box.

    Returns:
        None if no convex combination of the rows of A lies inside the box. Otherwise,
        w, an array of shape (n,) of non-negative weights summing to 1 with
        ``|A.T @ w - t| <= tol``. This is any such point, not an optimal one.

    Raises:
        ValueError: If A is not 1- or 2-dimensional, t is not 1-dimensional, the
            length of t differs from the number of columns of A.
        RuntimeError: If the LP solver fails for a reason other than infeasibility.
    """
    A, t = _check_points_and_target(A, t)
    n = len(A)
    res = linprog(
        np.zeros(n),
        A_ub=np.vstack([A.T, -A.T]), b_ub=np.r_[t + 1, 1 - t],
        A_eq=np.ones((1, n)), b_eq=[1],
        bounds=(0, None), method="highs",
    )
    if res.status == 2:  # infeasible
        return None
    if not res.success:
        raise RuntimeError(f"Solver failed: {res.message}")
    return res.x


def _minimise_on_simplex(
    A: np.ndarray,
    t: np.ndarray,
    starts: list[np.ndarray],
    extra_constraints: list[dict] | None = None,
) -> np.ndarray:
    """Minimise ||A.T @ w - t||^2 over the simplex with SLSQP, trying each start in turn.

    The simplex is w >= 0 with sum(w) = 1. This is the shared core of ``_solve_qp`` and
    ``_solve_qp_box``; it assumes its inputs are already validated.

    Args:
        A: Array of shape (n, d); the n vectors each of dimension d, one per row.
        t: Array of shape (d,); the point to approximate.
        starts: Starting points, each an array of shape (n,), tried in order until
            SLSQP succeeds.
        extra_constraints: Optional additional scipy constraint dicts, e.g. a box.

    Returns:
        An array of shape (n,) of non-negative weights summing to 1.

    Raises:
        RuntimeError: If SLSQP fails from every starting point.
    """
    n = len(A)
    n_ones = np.ones(n)
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: n_ones}]
    constraints += extra_constraints or []
    for x0 in starts:
        # SLSQP's ftol is absolute, so normalise the loss or it fails to converge when the target is far away
        scale = max(np.sum((A.T @ x0 - t) ** 2), 1.0)
        res = minimize(
            lambda w: np.sum((A.T @ w - t) ** 2) / scale,
            x0,
            jac=lambda w: 2 * A @ (A.T @ w - t) / scale,
            bounds=[(0, None)] * n, constraints=constraints,
            method="SLSQP", options={"ftol": 1e-12, "maxiter": 500},
        )
        if res.success:
            weights = np.clip(res.x, 0, 1)
            return weights / weights.sum()
    raise RuntimeError(f"Solver failed: {res.message}")


def _starting_points(start: np.ndarray, n: int) -> list[np.ndarray]:
    """Starting points for SLSQP: start, then uniform weights, then their midpoint.

    SLSQP can fail from a start on the edge of the feasible region, so fall back to other points.
    """
    uniform = np.full(n, 1 / n)
    return [start, uniform, (start + uniform) / 2]


def _solve_qp(A: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Minimise ||A.T @ w - t||^2 over the simplex w >= 0, sum(w) = 1.

    Args:
        A: Array of shape (n, d); the n vectors each of dimension d, one per row. A
            1-dimensional array of shape (d,) is treated as a single vector (n = 1).
        t: Array of shape (d,); the point to approximate.

    Returns:
        An array of shape (n,) of non-negative weights summing to 1.

    Raises:
        ValueError: If A is not 1- or 2-dimensional, t is not 1-dimensional, or the
            length of t differs from the number of columns of A.
        RuntimeError: If SLSQP fails.
    """
    A, t = _check_points_and_target(A, t)
    return _minimise_on_simplex(A, t, starts=[np.full(len(A), 1 / len(A))])


def _solve_qp_box(A: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Minimise ||A.T @ w - t||^2 over the simplex, inside the box |A.T @ w - t| <= 1.

    The simplex is w >= 0 with sum(w) = 1, and the box is elementwise. Feasibility is
    checked first with ``_box_lp``, whose solution is used as the starting point.

    Args:
        A: Array of shape (n, d); the n vectors each of dimension d, one per row. A
            1-dimensional array of shape (d,) is treated as a single vector (n = 1).
        t: Array of shape (d,); the point to approximate, and the centre of the box.
        tol: Half-width of the box, either a scalar applied to every dimension or an
            array of shape (d,).

    Returns:
        An array of shape (n,) of non-negative weights summing to 1.

    Raises:
        ValueError: If A is not 1- or 2-dimensional, t is not 1-dimensional, the
            length of t differs from the number of columns of A, tol is neither a
            scalar nor an array of shape (d,), or no point lies inside the box.
        RuntimeError: If SLSQP fails from every starting point.
    """
    A, t = _check_points_and_target(A, t)
    start = _box_lp(A, t)
    if start is None:
        raise ValueError("No convex combination of the rows of A lies inside the box.")
    box = {
        "type": "ineq",
        "fun": lambda w: np.r_[(t + 1) - A.T @ w, A.T @ w - (t - 1)],
        "jac": lambda w: np.vstack([-A.T, A.T]),
    }
    return _minimise_on_simplex(A, t, _starting_points(start, len(A)), [box])


def _reduce_support(A, weights):
    """Caratheodory: shift weight along affine dependences until the support is affinely independent.

    The support is the set of rows of A with non-zero weight. Reduction stops when the matrix
    [A[support].T; ones] has full column rank, so at most d + 1 rows remain, and possibly fewer.
    The point A.T @ weights is unchanged.

    Args:
        A: Array of shape (n, d); the n vectors each of dimension d, one per row.
        weights: Array of shape (n,) of non-negative weights summing to 1. Not modified.

    Returns:
        An array of shape (n,) of non-negative weights summing to 1.
    """
    weights = weights.copy()
    weights[weights <= WEIGHT_EPS] = 0
    support = np.flatnonzero(weights)
    while True:
        M = np.vstack([A[support].T, np.ones(len(support))])
        if np.linalg.matrix_rank(M) == len(support):  # affinely independent
            break
        # mu satisfies sum(mu_i * A_i) = 0 and sum(mu_i) = 0, so it has both positive and negative entries
        mu = np.linalg.svd(M)[2][-1]
        positive = mu > WEIGHT_EPS
        ratios = weights[support][positive] / mu[positive]
        weights[support] -= ratios.min() * mu
        weights[support[positive][ratios.argmin()]] = 0  # should already be zero, up to rounding
        weights[weights <= WEIGHT_EPS] = 0
        support = np.flatnonzero(weights)
    return weights / weights.sum()


def _optimal_pairs(A, t):
    """Return the weights of the closest point to t on the line segment between all pairs of rows of A.

    The weights are clipped to [0, 1] to satisfy the convexity constraint.
    """
    # Get all pairs a, b
    i, j = np.triu_indices(len(A), k=1)
    a, b = A[i], A[j]
    d = a - b  # blend = b + w * d, where w is the fraction of solvent a

    dd = (d*d).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_closest = np.where(dd > 0, np.clip(((t - b) * d).sum(axis=1) / dd, 0, 1), 1.0)
    return w_closest, i, j


def _optimal_pairs_box(A, t):
    """Return the closest point to t on the line segment between all pairs of rows of A, inside the box |residual| <= 1.

    The weights are clipped to [0, 1] to satisfy the convexity constraint. If no pair can reach the box, return None.
    """
    w_closest, i, j = _optimal_pairs(A, t)

    # Get all pairs a, b
    a, b = A[i], A[j]
    d = a - b  # blend = b + w * d, where w is the fraction of solvent a

    # Bounds for w keeping every property inside the box: t - 1 <= b + w * d <= t + 1
    half_width = 1 + BOX_SLACK / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        at_lower, at_upper = (t - half_width - b) / d, (t + half_width - b) / d

    # Reverse the bounds for negative d, and take the intersection of all property bounds
    w_low = np.where(d > 0, at_lower, np.where(d < 0, at_upper, -np.inf)).max(axis=1)
    w_high = np.where(d > 0, at_upper, np.where(d < 0, at_lower, np.inf)).min(axis=1)
    w_low, w_high = np.maximum(w_low, 0), np.minimum(w_high, 1)
    fixed_outside_box = ((d == 0) & (np.abs(b - t) > half_width)).any(axis=1)  # same value in a property, out of the box
    feasible = (w_low <= w_high) & ~fixed_outside_box

    if not feasible.any():
        return None

    w_closest_box = np.where(feasible, np.clip(w_closest, w_low, w_high), np.nan)
    return w_closest_box, i, j

    
# --- Public API ---

def find_hull_blend(problem: Problem) -> Blend | None:
    """A blend that hits the target exactly, or None if the target is outside the convex hull."""
    A, t = problem.scaled_solvents, problem.scaled_target
    weights = _hull_check_lp(A, t)
    if weights is None:
        return None
    weights = _reduce_support(A, weights)
    support = np.flatnonzero(weights > 0)
    return _make_blend(problem, support, weights[support])


def find_optimal(problem):
    """Find optimal blend ignoring tolerance box."""
    A, t = problem.scaled_solvents, problem.scaled_target
    weights = _solve_qp(A, t)
    weights = _reduce_support(A, weights)
    support = np.flatnonzero(weights > 0)
    return _make_blend(problem, support, weights[support])


def find_optimal_box(problem):
    """Find optimal blend inside the tolerance box."""
    A, t = problem.scaled_solvents, problem.scaled_target
    try:
        weights = _solve_qp_box(A, t)
    except ValueError:
        return None
    weights = _reduce_support(A, weights)
    support = np.flatnonzero(weights > 0)
    return _make_blend(problem, support, weights[support])


def find_pair_blends(problem):
    """Return a list of Blend objects for every pair of solvents, optimised to minimise
    |residual|^2"""
    A, t = problem.scaled_solvents, problem.scaled_target
    if problem.n_solvents < 2:
        raise ValueError("Need at least 2 solvents to find pair blends.")
    
    w_closest, i, j = _optimal_pairs(A, t)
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
    
    result = _optimal_pairs_box(A, t)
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
    blend_list = [_make_blend(problem, triple, _solve_qp(A[triple], t)) for triple in triples]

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
                weights = _solve_qp_box(A[triple], t)
            except ValueError:  # no blend of this triple is inside the box
                continue
            box_list.append(_make_blend(problem, triple, weights))
        box_list.sort(key=lambda blend: blend.loss)

    blend_list.sort(key=lambda blend: blend.loss)
    return blend_list, box_list
