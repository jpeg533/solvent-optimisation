import itertools
import numpy as np
import pandas as pd
from scipy import optimize
from functools import partial


def l2_norm(x):
    """
    Calculate the L2 norm of a vector.
    """
    return np.linalg.norm(x, ord=2)


def l1_norm(x):
    """
    Calculate the L1 norm of a vector.
    """
    return np.linalg.norm(x, ord=1)


def objective_func(x, mat, target, norm: func = l2_norm, weights=None):
    diff = x @ mat - target
    if not weights:
        weights = np.ones_like(diff)

    return norm(weights * diff)  # weighted norm of the difference between approximation and target


def get_weights(tolerance):
    weights = 1 / tolerance
    normalised_weights = weights / np.linalg.norm(weights)
    return normalised_weights


def optimise(mat, target, tolerance):
    m = mat.shape[0]  # number of solvents
    n = mat.shape[1]  # number of properties

    # Define optimisation constraints
    B1 = np.identity(m)
    lb1 = np.zeros(m)
    ub1 = np.ones(m)
    B2 = np.ones(m)
    ineq_cons = optimize.LinearConstraint(B1, lb=lb1, ub=ub1)  # enforces lb <= B.dot(x) <= ub
    eq_cons = optimize.LinearConstraint(B2, lb=1, ub=1)
    x0 = np.full(m, 1/m)  # create starting value for optimiser

    weights = get_weights(tolerance)

    f = partial(objective_func, mat=mat, target=target, weights=weights)  # create objective function to minimize

    optim_results = optimize.minimize(f, x0, constraints=[ineq_cons, eq_cons])
    x_optim = optim_results.x

    sol_approx = x_optim @ mat
    diff = sol_approx - target

    return x_optim, diff

    
def solvent_optimisation(data_filename: str, target: np.ndarray, tolerance: np.ndarray, no_of_solvents: int):
    data = pd.read_csv(data_filename, header=None)
    solvent_set = np.array(data)  # convert to array
    m = no_of_solvents
    subsets = itertools.combinations(solvent_set, m)

    # Define optimisation constraints - only need to do this once
    B1 = np.identity(m)
    lb1 = np.zeros(m)
    ub1 = np.ones(m)
    B2 = np.ones(m)
    ineq_cons = optimize.LinearConstraint(B1, lb=lb1, ub=ub1)  # enforces lb <= B.dot(x) <= ub
    eq_cons = optimize.LinearConstraint(B2, lb=1, ub=1)
    x0 = np.full(m, 1/m)  # create starting value for optimiser

    weights = get_weights(tolerance)

    sols = []
    for A in subsets:
        solvent_array = np.array(A)
        matA = solvent_array[:, 1:]  # mxn array of numerical values only, rows are solvents, columns properties
        f = partial(objective_func, mat=matA, target=target, weights=weights)  # create objective function to minimize

        optim_results = optimize.minimize(f, x0, constraints=[ineq_cons, eq_cons])
        x_optim = optim_results.x
        
        sol_approx = x_optim @ matA
        
        diff = sol_approx - target
        if (np.abs(diff) <= tolerance).all():
            solvent_names = solvent_array[:, 0]
            solvent_system = '/'.join(solvent_names)
            sol = np.concatenate((np.array([solvent_system]), x_optim, diff))
            sols.append(sol)

    if len(sols) == 0:
        print('No solutions found within tolerance')
    else:
        sols_array = np.array(sols)
        
        solvent_proportion_headers = []
        for i in range(m):
            solvent_proportion_headers.append('ProportionSolvent' + str(i+1))

        diff_property_headers = []
        for i in range(len(target)):
            diff_property_headers.append('DifferenceProperty' + str(i+1))

        column_names = ['SolventSystem'] + solvent_proportion_headers + diff_property_headers
        solutions = pd.DataFrame(data=sols_array, columns=column_names)

    return solutions


if __name__ == '__main__':
    # -----------------------------------------------------------------------------------------------------
    target = np.array([17.3, 11.1, 4.9])   # set your target vector
    tolerance = np.array([0.2, 0.1, 0.1])  # your tolerance for difference between approximation and target
    filename = 'Solvents\HSP_Solvents.csv'          # set your filename
    no_of_solvents = 2                     # set your number of solvents
    # -----------------------------------------------------------------------------------------------------

    solvent_optimisation(filename, target, tolerance, no_of_solvents)


