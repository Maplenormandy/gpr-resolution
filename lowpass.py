"""
Functions related to the low-pass filter interpretation
"""
import numpy as np
import scipy.special

def snr_estimate(l, s2, data_x, data_yerr, x_bounds=None):
    """
    Helper function for estimating the signal-to-noise rate, equation (10) in the paper
    """
    if x_bounds is not None:
        mask = (data_x >= x_bounds[0]) & (data_x <= x_bounds[1])
        data_x = data_x[mask]
        data_yerr = data_yerr[mask]

    # Compute the average spacing in x, \overline{\Delta x}
    delta_x = np.average(np.diff(np.sort(data_x)))
    # Compute the noise power, \overline{\sigma_{\varepsilon}^2}
    noise_power = np.mean(data_yerr ** 2)

    # Compute the signal-to-noise rate using equation (10)
    return (s2 / noise_power) * (l / delta_x)

def filter_cutoff_dimensionless(snr, nu):
    """
    Computes the dimensionless cutoff frequency 2 pi xi_* l for a low-pass filter using equation (8).
    """
    if np.isfinite(nu):
        # Compute C_\nu
        const = np.sqrt(2*np.pi) * scipy.special.gamma(nu+0.5) / scipy.special.gamma(nu) / np.sqrt(nu)
        # Use equation (8) to compute the normalized cutoff frequency 2 \pi \xi_* \ell
        xi_norm = np.sqrt(2 * nu * ((const * snr) ** (2.0 / (2 * nu + 1)) - 1))
    else:
        # Compute C_\infty
        const = np.sqrt(2*np.pi)
        # Use equation (8) to compute the normalized cutoff frequency 2 \pi \xi_* \ell
        xi_norm = np.sqrt(2*np.log(const*snr))

    return xi_norm

def filter_cutoff(snr, l, nu):
    """
    Computes the cutoff frequency for a low-pass filter using equation (8). Returns in dimensional
    units the real cutoff frequency.
    """
    xi_norm = filter_cutoff_dimensionless(snr, nu)

    return xi_norm / (2*np.pi*l)

def transfer_func(xi, snr, nu):
    """
    Computes the transfer function H(xi) for a given S and nu via equations (6) and (7)
    """
    if np.isfinite(nu):
        const = np.sqrt(2*np.pi) * scipy.special.gamma(nu+0.5) / scipy.special.gamma(nu) / np.sqrt(nu)
        kappa = const * (1 + xi**2 / 2 / nu) ** (-(nu+0.5))
    else:
        const = np.sqrt(2*np.pi)
        kappa = const * np.exp(-xi**2 / 2)

    transfer = kappa / (1/snr + kappa)
    return transfer