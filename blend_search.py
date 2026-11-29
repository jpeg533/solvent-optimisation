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


def _make_blend(problem, indices, weights, boxed=False):
    scaled_point = weights @ problem.scaled_solvents[list(indices)]
    scaled_residual = scaled_point - problem.scaled_target

    fitted_point = scaled_point * problem.tolerance
    residual = fitted_point - problem.target
    R_a = np.sqrt(np.array([4, 1, 1]) @ (residual**2))
    if boxed:
        in_tolerance = bool(np.all(residual <= problem.tolerance + BOX_SLACK))
    else:
        in_tolerance = None
    return Blend(
        indices=tuple(int(i) for i in indices),
        weights=weights,
        properties=scaled_point * problem.tolerance,
        loss=float(scaled_residual @ scaled_residual),
        R_a=float(R_a),
        in_tolerance=in_tolerance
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


def _check_tol(tol: float | np.ndarray, d: int) -> np.ndarray:
    """Validate that tol is a scalar or has shape (d,), and return it as an array.

    Raises:
        ValueError: If tol is neither a scalar nor an array of shape (d,).
    """
    tol = np.asarray(tol)
    if tol.ndim > 1 or (tol.ndim == 1 and tol.shape[0] != d):
        raise ValueError(f"tol must be a scalar or have shape ({d},), got shape {tol.shape}")
    return tol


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


def _box_lp(A: np.ndarray, t: np.ndarray, tol: float | np.ndarray = 1) -> np.ndarray | None:
    """Find any convex combination of the rows of A that lies inside a box around t.

    The box is |A.T @ w - t| <= tol, elementwise.

    Args:
        A: Array of shape (n, d); the n vectors each of dimension d, one per row. A
            1-dimensional array of shape (d,) is treated as a single vector (n = 1).
        t: Array of shape (d,); the centre of the box.
        tol: Half-width of the box, either a scalar applied to every dimension or an
            array of shape (d,).

    Returns:
        None if no convex combination of the rows of A lies inside the box. Otherwise,
        w, an array of shape (n,) of non-negative weights summing to 1 with
        ``|A.T @ w - t| <= tol``. This is any such point, not an optimal one.

    Raises:
        ValueError: If A is not 1- or 2-dimensional, t is not 1-dimensional, the
            length of t differs from the number of columns of A, or tol is neither a
            scalar nor an array of shape (d,).
        RuntimeError: If the LP solver fails for a reason other than infeasibility.
    """
    A, t = _check_points_and_target(A, t)
    tol = _check_tol(tol, len(t))
    n = len(A)
    res = linprog(
        np.zeros(n),
        A_ub=np.vstack([A.T, -A.T]), b_ub=np.r_[t + tol, tol - t],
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
            weights = np.clip(res.x, 0, None)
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


def _solve_qp_box(A: np.ndarray, t: np.ndarray, tol: float | np.ndarray = 1) -> np.ndarray:
    """Minimise ||A.T @ w - t||^2 over the simplex, inside the box |A.T @ w - t| <= tol.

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
    tol = _check_tol(tol, len(t))
    start = _box_lp(A, t, tol)
    if start is None:
        raise ValueError("No convex combination of the rows of A lies inside the box.")
    box = {
        "type": "ineq",
        "fun": lambda w: np.r_[(t + tol) - A.T @ w, A.T @ w - (t - tol)],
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


def _optimal_pairs_box(A, t, tol):
    """Return the closest point to t on the line segment between all pairs of rows of A, inside the box |residual| <= tol.

    The weights are clipped to [0, 1] to satisfy the convexity constraint. If no pair can reach the box, return None.
    """
    # Get all pairs a, b
    i, j = np.triu_indices(len(A), k=1)
    a, b = A[i], A[j]
    d = a - b  # blend = b + w * d, where w is the fraction of solvent a

    w_closest, _ = _optimal_pairs(A, t)

    # Bounds for w keeping every property inside the box: t - tol <= b + w * d <= t + tol
    with np.errstate(divide="ignore", invalid="ignore"):
        at_lower, at_upper = (t - tol - b) / d, (t + tol - b) / d

    # Reverse the bounds for negative d, and take the intersection of all property bounds
    w_low = np.where(d > 0, at_lower, np.where(d < 0, at_upper, -np.inf)).max(axis=1)
    w_high = np.where(d > 0, at_upper, np.where(d < 0, at_lower, np.inf)).min(axis=1)
    w_low, w_high = np.maximum(w_low, 0), np.minimum(w_high, 1)
    fixed_outside_box = ((d == 0) & (np.abs(b - t) > tol)).any(axis=1)  # same value in a property, out of the box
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


def is_box_feasible(problem: Problem) -> bool:
    """True if some blend of the solvents is inside the tolerance box."""
    return _box_lp(problem.scaled_solvents, problem.scaled_target, problem.tolerance) is not None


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
        weights = _solve_qp_box(A, t, problem.tolerance)
    except ValueError:
        return None
    weights = _reduce_support(A, weights)
    support = np.flatnonzero(weights > 0)
    return _make_blend(problem, support, weights[support], boxed=True)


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
    
    result = _optimal_pairs_box(A, t, problem.tolerance)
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
            np.array([w_closest_box[k], 1 - w_closest_box[k]]),
            boxed=True
        )
        blend_list.append(blend)
    blend_list.sort(key=lambda blend: blend.loss)
    return blend_list


    
def find_pair_blends(problem):
    """Every pair of solvents with a blend inside the tolerance box, plus the closest pair. Closed form."""
    A, t = problem.scaled_solvents, problem.scaled_target
    if problem.n_solvents < 2:
        return ComboResult([], None)

    # Get all solvent pairs a, b
    i, j = np.triu_indices(problem.n_solvents, k=1)
    a, b = A[i], A[j]
    d = a - b  # blend = b + w * d, where w is the fraction of solvent a

    # Unboxed optimum: closest point to the target on the segment
    # Solving quadratic ||b + w * d - t||^2 gives w = ((t - b) . d) / (d . d), clipped to [0, 1]
    dd = (d * d).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_closest = np.where(dd > 0, np.clip(((t - b) * d).sum(axis=1) / dd, 0, 1), 1.0)
    residual = b + w_closest[:, None] * d - t
    loss = (residual ** 2).sum(axis=1)

    # Range of w keeping every property inside the box: t - 1 <= b + w * d <= t + 1
    with np.errstate(divide="ignore", invalid="ignore"):
        at_lower, at_upper = (t - 1 - b) / d, (t + 1 - b) / d
    w_low = np.where(d > 0, at_lower, np.where(d < 0, at_upper, -np.inf)).max(axis=1)
    w_high = np.where(d > 0, at_upper, np.where(d < 0, at_lower, np.inf)).min(axis=1)
    w_low, w_high = np.maximum(w_low, 0), np.minimum(w_high, 1)
    fixed_outside_box = ((d == 0) & (np.abs(b - t) > 1 + BOX_SLACK)).any(axis=1)  # same value in a property, out of the box
    feasible = (w_low <= w_high + BOX_SLACK) & ~fixed_outside_box

    def pair_blend(k, w):
        return _make_blend(problem, (i[k], j[k]), np.array([w, 1 - w]))

    within = []
    for k in np.flatnonzero(feasible):
        within.append(pair_blend(k, min(max(w_closest[k], w_low[k]), w_high[k])))
    within.sort(key=lambda blend: blend.loss)

    best = loss.argmin()
    return ComboResult(within, pair_blend(best, w_closest[best]))


def find_triple_blends(problem, pairs):
    """Triples with a blend inside the tolerance box, plus the closest triple.

    Triples containing a pair already in `pairs.within_tolerance` are left out, and blends that
    don't use all three solvents are dropped.
    """
    A, t = problem.scaled_solvents, problem.scaled_target
    n_solvents = problem.n_solvents
    if n_solvents < 3:
        return ComboResult([], None)

    triples = np.array(list(combinations(range(n_solvents), 3)))

    # The blend lies inside the bounding box of its solvents, which bounds both reachability and loss
    corners = A[triples]
    gap = np.maximum(np.maximum(corners.min(axis=1) - t, t - corners.max(axis=1)), 0)
    loss_bound = (gap ** 2).sum(axis=1)
    can_reach_box = gap.max(axis=1) <= 1 + BOX_SLACK

    pair_ok = np.zeros((n_solvents, n_solvents), dtype=bool)
    for blend in pairs.within_tolerance:
        pair_ok[blend.indices[0], blend.indices[1]] = pair_ok[blend.indices[1], blend.indices[0]] = True
    contains_pair = pair_ok[triples[:, 0], triples[:, 1]] | pair_ok[triples[:, 0], triples[:, 2]] | pair_ok[triples[:, 1], triples[:, 2]]

    unboxed = {}  # triple number -> Blend, shared by the two searches below

    def unboxed_blend(k):
        if k not in unboxed:
            unboxed[k] = _make_blend(problem, triples[k], _solve_qp(A[triples[k]], t))
        return unboxed[k]

    closest = None
    for k in np.argsort(loss_bound):
        if closest is not None and loss_bound[k] >= closest.loss:
            break
        blend = unboxed_blend(k)
        if closest is None or blend.loss < closest.loss:
            closest = blend

    within = []
    for k in np.flatnonzero(can_reach_box & ~contains_pair):
        blend = unboxed_blend(k)
        if not blend.in_tolerance:
            if _box_lp(A[triples[k]], t) is None:
                continue
            blend = _make_blend(problem, triples[k], _solve_qp_box(A[triples[k]], t))
        if blend.in_tolerance and blend.weights.min() > WEIGHT_EPS:
            within.append(blend)
    within.sort(key=lambda blend: blend.loss)

    return ComboResult(within, closest)
