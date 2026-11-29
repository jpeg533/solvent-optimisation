"""Solvers for convex combinations of vectors, used by blend_search.

A is an (n, d) array with one vector per row and t the target of shape (d,). Both are in
tolerance-scaled units, so the box around the target is |A.T @ w - t| <= 1.
"""
import numpy as np
from scipy.optimize import linprog, minimize

WEIGHT_EPS = 1e-9  # weights at or below this count as zero
BOX_SLACK = 1e-6   # numerical slack when testing |residual| <= 1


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


def hull_check_lp(A: np.ndarray, t: np.ndarray) -> np.ndarray | None:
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

    The simplex is w >= 0 with sum(w) = 1. This is the shared core of ``solve_qp`` and
    ``solve_qp_box``; it assumes its inputs are already validated.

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


def solve_qp(A: np.ndarray, t: np.ndarray) -> np.ndarray:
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


def solve_qp_box(A: np.ndarray, t: np.ndarray) -> np.ndarray:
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


def reduce_support(A, weights):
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


def optimal_pairs(A, t):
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


def optimal_pairs_box(A, t):
    """Return the closest point to t on the line segment between all pairs of rows of A, inside the box |residual| <= 1.

    The weights are clipped to [0, 1] to satisfy the convexity constraint. If no pair can reach the box, return None.
    """
    w_closest, i, j = optimal_pairs(A, t)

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
