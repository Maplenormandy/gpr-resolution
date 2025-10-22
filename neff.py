"""
This file contains helper functions for computing Neff from a GPR fit from scikit-learn
"""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
import scipy.linalg

def compute_neff(gpr: GaussianProcessRegressor, fit_x: np.ndarray, data_yerr: np.ndarray, op: np.ndarray | None = None, bins: np.ndarray | None = None, return_beta: bool = False):
    """
    Computes Neff using equations (13)-(17) in the paper.

    To port this function to another GPR package, one only needs to compute the Cholesky factorization of [k(X,X) + Sigma_{varepsilon}], and replace that in the corresponding lines of code

    Parameters:
    - gpr: Fitted GaussianProcessRegressor object from scikit-learn.
    - fit_x: numpy array of shape (nfit,) of x values where the GPR is evaluated.
    - data_yerr: numpy array of shape (n_data,) of observational errors corresponding to the training data.
    - op: Optional numpy array of shape (n_data,n_data) representing a linear operator applied to the GPR predictions; shape should be (Nfit, Nfit) where Nfit is the length of fit_x.
    - bins: Optional numpy array of shape (nfit,) which gives the bin index for each fit_x point; if provided, then the binned Neff is computed. Assumes the bins are indexed 0, 1, 2, ..., M.
    - return_beta: If True, also returns the regression coefficients beta used in the fit.
    Returns:
    - neff: numpy array of shape (nfit,) computing Neff
    - beta: Regression coefficients of shape (ndata, nfit) (if return_beta is True)
    """

    # This is the k(X_data, X_fit) term in equation (2)
    if fit_x.ndim == 1:
        fit_x = fit_x.reshape((-1,1))
    k_data_fit = gpr.kernel_(gpr.X_train_, fit_x)
    # gpr.L_ is the lower triangular Cholesky factor of [k(X,X) + \Sigma_{\varepsilon}]; this step computes the
    # regression coefficients. Its shape is (N_data, N_fit).
    beta = scipy.linalg.cho_solve((gpr.L_, True), k_data_fit)

    # If an operator is provided, apply it to beta
    if op is None:
        beta_op = beta
    else:
        # Notice we apply the transpose; the fit is beta.T @ data_y, so op @ beta.T @ data_y = (beta @ op.T).T @ data_y
        beta_op = beta @ op.T

    # b is a vector with coefficients \sigma_i \beta_i(x)
    b = beta_op * data_yerr[:,np.newaxis]
    # Compute the information per measurement using equation (13)
    info = b**2 / (np.sum(b**2, axis=0)**2)[np.newaxis,:]

    # If bins are provided, sum the information within each bin
    if bins is not None:
        n_bins = np.max(bins) + 1
        info_binned = np.zeros((n_bins, info.shape[1]))
        for i in range(n_bins):
            info_binned[i,:] = np.sum(info[bins == i,:], axis=0)
        info = info_binned

    # Compute Neff using equation (17)
    neff = np.sum(info, axis=0) **2 / np.sum(info**2, axis=0)

    if return_beta:
        return (neff, beta_op)
    else:
        return neff