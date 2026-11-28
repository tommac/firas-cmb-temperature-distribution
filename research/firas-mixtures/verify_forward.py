"""Check the published-width test by adaptive integration and a simultaneous fit."""
import numpy as np
from scipy.constants import c, h, k
from scipy.integrate import quad, quad_vec
from scipy.linalg import eigh
from scipy.optimize import least_squares

from fit_mixtures import DATA, CORRELATION
from forward_inversion import PARAMETERS


def density(temperature):
    t = (temperature - 1) / 5
    return 0.982 * sum(a * np.exp(-b*t*t) * np.sinh(d*d*t)
                       for a, b, d in PARAMETERS) / 4


def verify(mask, full_width, expected):
    wave, _, residual, error, galaxy = np.loadtxt(DATA).T
    indices = np.flatnonzero(mask)
    lags = np.abs(indices[:, None] - indices)
    covariance = np.asarray(CORRELATION)[lags] * np.outer(error[mask], error[mask])
    eigenvalues, vectors = eigh(covariance)
    whitener = vectors.T / np.sqrt(eigenvalues[:, None])
    freq = wave[mask] * 100 * c
    amplitude = 2 * h * freq**3 / c**2 * 1e23
    thermal_energy = h * freq / k
    integral = quad(density, 1, 6, epsabs=1e-12)[0]
    mean = quad(lambda t: t * density(t), 1, 6, epsabs=1e-12)[0] / integral

    def brightness(temp):
        return amplitude / np.expm1(thermal_energy / temp)

    def mismatch(params):
        center, foreground = params
        if full_width:
            intensity = quad_vec(lambda t: density(t) * brightness(t + center - mean),
                                 1, 6, epsrel=1e-11)[0] / integral
        else:
            intensity = brightness(center)
        prediction = intensity - brightness(2.725) + foreground * galaxy[mask]
        return np.einsum("ij,j->i", whitener, prediction - residual[mask])

    result = least_squares(mismatch, [2.72, 0.0], method="lm", ftol=1e-12, xtol=1e-12)
    statistic = result.fun @ result.fun
    print(f"{sum(mask)} channels, published width={full_width}, chi2={statistic:.5f}")
    if not result.success or abs(statistic - expected) > 0.02:
        raise AssertionError(f"Fit disagrees with manuscript value {expected}")


if __name__ == "__main__":
    all_channels = np.ones(43, dtype=bool)
    unused = all_channels.copy()
    unused[[4, 10, 13, 16, 19]] = False
    verify(all_channels, False, 49.77284)
    verify(all_channels, True, 416717.02527)
    verify(unused, False, 43.93173)
    verify(unused, True, 371205.40372)
