import numpy as np
from scipy.optimize import linprog

linprog(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=(0, None), method='highs', callback=None, options=None, x0=None, integrality=None)[so
class FeasibleRegion:
    def __init__(self, solvent_matrix, target_vector, tolerance):
        self.mat = solvent_matrix
        self.targ_vec = target_vector
        self.tol = tolerance

        self.A_ub = np.hstack([-self.mat, self.mat]).T
        self.b_ub = np.r_[self.tol - self.targ_vec, self.tol + self.targ_vec]
        self.A_eq = np.ones((1, self.mat.shape[0]))
        self.b_eq = np.array([1])

        self.res = None

    def _is_feasible(self):
        c = np.zeros(self.mat.shape[0])
        self.res = linprog(
            c,                               # 0 objective function (we just want to check feasibility)
            A_ub=self.A_ub, b_ub=self.b_ub,  # tolerance bounding box of target vector
            A_eq=self.A_eq, b_eq=self.b_eq,
            bounds=(0, None),
            method='highs'
        )

        if self.res.success:
            return True
        else:
            return False

    def check_solution(self, solution_vector):
        # TODO: Add checks for dimension

        # Check convex combination:
        if not (np.all(solution_vector >= 0) and np.isclose(np.sum(solution_vector), 1)):
            return False
        
        # Check within tolerance:
        elif not np.all(np.abs(self.mat.T @ solution_vector - self.targ_vec) <= self.tol):
            return False
        else:
            return True

    def solve_and_check(self):
        if self._is_feasible():
            sol = self.res.x
            if self.check_solution(sol):
                return True, sol
        else:
            return False, None

