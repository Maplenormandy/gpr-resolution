"""
File containing some utility functions
"""
import numpy as np

# %% Data utility functions

def load_datfile(filename):
    data = dict()

    with open(filename, 'r') as f:
        lines = f.readlines()
        ncol = len(lines[3].split())
        nrow = len(lines)-3

        col_labels = lines[1].split()
        col_units = lines[2].split()

        for c in range(ncol):
            data[col_labels[c]] = np.empty(nrow)

        for k in range(nrow):
            rowdata = list(map(float,lines[k+3].split()))
            for c in range(ncol):
                data[col_labels[c]][k] = rowdata[c]

    return data

# %% Mathematical helper functions

def find_zero_crossings(f, t, return_directions=False):
    """
    Finds zero crossings of f and refines their locations using linear interpolation.

    Parameters:
    - f: 1D numpy array of function values.
    - t: 1D numpy array of corresponding time values (same length as f).
    - return_directions: If True, also returns the direction of each crossing.
    Returns:
    - crossings: 1D numpy array of refined zero-crossing times.
    - directions: 1D numpy array of directions of crossing (-1 for negative-to-positive, 1 for positive-to-negative).
    """
    # Find indices where a zero crossing occurs
    sign_changes = np.sign(f[:-1]) * np.sign(f[1:]) < 0

    # Find the indices just before the crossings
    crossing_indices = np.where(sign_changes)[0]

    # Refine crossing times using linear interpolation
    crossings = []
    directions = []
    for idx in crossing_indices:
        # Linear interpolation: t_cross = t1 - f1 * (t2 - t1) / (f2 - f1)
        t1, t2 = t[idx], t[idx + 1]
        f1, f2 = f[idx], f[idx + 1]
        t_cross = t1 - f1 * (t2 - t1) / (f2 - f1)
        crossings.append(t_cross)

        # Determine crossing direction
        direction = np.sign(f2 - f1)
        directions.append(direction)
    
    if return_directions:
        return np.array(crossings), np.array(directions)
    else:
        return np.array(crossings)

def refine_max_position(f, t):
    """
    Finds the position of the absolute maximum of f and refines its location using a quadratic fit.

    Parameters:
    - f: 1D numpy array of function values.
    - t: 1D numpy array of corresponding positions (same length as f).

    Returns:
    - t_max_refined: Refined position of the maximum.
    - f_max_refined: Refined value of the maximum.
    """
    # Find the index of the absolute maximum
    max_idx = np.argmax(f)

    # Check if neighbors exist for quadratic fitting
    if max_idx == 0 or max_idx == len(f) - 1:
        # Cannot refine if the maximum is at the boundary
        return t[max_idx], f[max_idx]
    
    # Extract points for quadratic fitting
    f1, f2, f3 = f[max_idx - 1], f[max_idx], f[max_idx + 1]
    t1, t2, t3 = t[max_idx - 1], t[max_idx], t[max_idx + 1]
    
    # Fit a quadratic: f(t) = a * t^2 + b * t + c
    # Solve for a, b, c using the three points
    A = np.array([
        [t1**2, t1, 1],
        [t2**2, t2, 1],
        [t3**2, t3, 1]
    ])
    b = np.array([f1, f2, f3])
    a, b, c = np.linalg.solve(A, b)

    # Refined maximum position (vertex of the parabola)
    t_max_refined = -b / (2 * a)

    # Refined maximum value
    f_max_refined = a * t_max_refined**2 + b * t_max_refined + c

    return t_max_refined, f_max_refined

def compute_grad_mat(fit_x):
    """
    Function for computing a finite difference gradient matrix.
    """
    # Compute the finite difference gradient operator
    grad_op = 0.5*(np.diag(np.ones(len(fit_x)-1), k=1) - np.diag(np.ones(len(fit_x)-1), k=-1))
    grad_op[0,:2] = [-1,1]
    grad_op[-1,-2:] = [-1,1]
    grad_op = grad_op / np.median(np.diff(fit_x))

    return grad_op


# %% Pedestal analysis helpers

def compute_fwhm(fit_x, fit_dydx):
    """
    Computes the FWHM of the given gradient array
    """

    # Get the maximum gradient
    gmax = np.max(-fit_dydx)
    halfmax = gmax / 2.0

    # Determine when the derivative crosses through the half-maximum
    crossings, directions = find_zero_crossings(fit_dydx + halfmax, fit_x, return_directions=True)

    # Keep it simple; just take the width as being between the first and last crossing
    if len(crossings) >= 2:
        fwhm = crossings[-1] - crossings[0]
    else:
        fwhm = np.nan
    return fwhm