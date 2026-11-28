"""Forward test of Konar, Bose & Paul (2021), equations 2, 10, 14 and 15.

Run with NumPy and SciPy. Optionally pass --plot PATH to save the figure.
Intensities are in kJy/sr and temperatures are in K.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.constants import c, h, k
from scipy.linalg import cholesky, solve_triangular, toeplitz
from scipy.optimize import brentq, minimize_scalar
from scipy.special import roots_legendre

from fit_mixtures import CORRELATION, DATA, DIGEST, TREF, planck


# Table 2. Each row comes from a triplet drawn from five distinct wavelengths.
PARAMETERS = [(2.299e-16, 327.813, 14.884), (2.811e-16, 331.555, 14.909),
              (2.136e-16, 331.808, 14.938), (2.290e-16, 324.566, 14.846)]
INPUT_WAVELENGTHS = [918, 1049, 1224, 1468, 2451]  # micrometres


def published_distribution(order):
    nodes, weights = roots_legendre(order)
    temperature = 3.5 + 2.5 * nodes  # [1, 6] K
    t = (temperature - 1) / 5
    density = np.mean([a * np.exp(-b * t**2) * np.sinh(d**2 * t)
                       for a, b, d in PARAMETERS], axis=0)
    mass = weights * 2.5 * 0.982 * density
    return temperature, mass


class ForwardFit:
    def __init__(self, table, mask, order=128, tilt=False, gray=False, dust=False):
        wave, _, residual, error, galaxy = table.T
        covariance = toeplitz(CORRELATION) * np.outer(error, error)
        self.chol = cholesky(covariance[np.ix_(mask, mask)], lower=True)
        self.frequency = wave[mask] * 100 * c
        self.reference = planck(self.frequency, TREF)
        self.data = residual[mask]
        self.gray = gray
        nuisance = [galaxy[mask]]
        if tilt:
            nuisance.append(galaxy[mask] * np.log(wave[mask] / 10))
        if dust:
            # Fixsen section 6.1 used a modified blackbody for foreground
            # removal. Refit both tangent directions of that earlier fit.
            x = h * self.frequency / (k * 9.0)
            dust_shape = (wave[mask] / 10)**2 * planck(self.frequency, 9.0)
            dust_shape /= np.max(dust_shape)
            nuisance.extend([dust_shape, dust_shape * x / (-np.expm1(-x))])
        self.nuisance = np.column_stack(nuisance)
        temps, masses = published_distribution(order)
        self.total = masses.sum()
        self.weights = masses / self.total
        self.mean = self.weights @ temps
        self.offsets = temps - self.mean
        self.std = np.sqrt(self.weights @ self.offsets**2)

    def residuals(self, center, width_scale, literal=False):
        temps = center + width_scale * self.offsets
        intensity = np.sum(planck(self.frequency[:, None], temps) * self.weights, axis=1)
        if literal:
            intensity *= self.total
        difference = self.data - (intensity - self.reference)
        # The gray coefficient multiplies the whole candidate spectrum, so
        # coefficient zero corresponds to the original unit normalization.
        columns = self.nuisance
        if self.gray:
            columns = np.column_stack([columns, intensity])
        design = solve_triangular(self.chol, columns, lower=True)
        rhs = solve_triangular(self.chol, difference, lower=True)
        params = np.linalg.lstsq(design, rhs, rcond=None)[0]
        residuals = difference - columns @ params
        whitened = rhs - design @ params
        return float(whitened @ whitened), residuals, params

    def profile(self, width_scale, literal=False):
        objective = lambda temperature: self.residuals(temperature, width_scale, literal)[0]
        result = minimize_scalar(objective, bounds=(2.55, 2.88), method="bounded",
                                 options={"xatol": 1e-12})
        assert result.success and 2.551 < result.x < 2.879
        return result.fun, result.x


def compare(model, label):
    chi0, temp0 = model.profile(0)
    chi1, temp1 = model.profile(1)
    print(f"{label}: single T {temp0:.7f}, chi2 {chi0:.4f}; "
          f"full width, adjusted mean {temp1:.7f}, chi2 {chi1:.4f}")
    return chi0, chi1


def plot(path, model, table):
    import matplotlib.pyplot as plt

    wave, _, _, errors, _ = table.T
    fig, panels = plt.subplots(2, 1, sharex=True, figsize=(6.55, 3.65))
    for panel, scale, title in zip(panels, (1, 0), (
            "Published temperature spread, refitted mean", "Single temperature, refitted mean")):
        _, center = model.profile(scale)
        _, residual, _ = model.residuals(center, scale)
        panel.axhline(0, color="0.55", linewidth=.7)
        panel.errorbar(wave, residual, yerr=errors, fmt=".", color="#104875",
                       markersize=4, elinewidth=.8)
        panel.set_title(title, loc="left", fontsize=10)
        panel.set_ylabel("Data − fit\n(kJy/sr)", fontsize=9)
        panel.spines[["top", "right"]].set_visible(False)
        panel.tick_params(labelsize=8)
    panels[-1].set_xlabel("Wavenumber (cm⁻¹)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    assert sha256(DATA.read_bytes()).hexdigest() == DIGEST
    table = np.loadtxt(DATA)
    wave = table[:, 0]
    all_channels = np.ones(len(wave), dtype=bool)
    unused = all_channels.copy()
    for wavelength in INPUT_WAVELENGTHS:
        idx = np.argmin(abs(wave - 10000 / wavelength))
        assert abs(wave[idx] - 10000 / wavelength) < .025
        unused[idx] = False
    assert sum(unused) == 38
    base = ForwardFit(table, all_channels)
    print(f"Eq. 15 integral {base.total:.8f}, normalized mean {base.mean:.8f} K, "
          f"rms width {base.std:.8f} K")
    print("Removed training bins (cm^-1):", wave[~unused])
    print("Eq. 15 with published mean and coefficients, and free foreground, chi2:",
          base.residuals(base.mean, 1, literal=True)[0])
    chi0, chi1 = compare(base, "43 channels, Galaxy")
    print("Literal normalization, adjustable mean:", base.profile(1, literal=True))
    higher_order = ForwardFit(table, all_channels, order=256)
    assert abs(chi1 - higher_order.profile(1)[0]) < 1e-3
    compare(ForwardFit(table, unused), "38 unused channels, Galaxy")
    compare(ForwardFit(table, all_channels, tilt=True), "43 channels, Galaxy and tilt")
    compare(ForwardFit(table, unused, tilt=True, gray=True), "38 unused channels, Galaxy, tilt, gray")
    for label, mask in [("all 43", all_channels), ("unused 38", unused)]:
        compare(ForwardFit(table, mask, tilt=True, gray=True, dust=True),
                f"{label}, Galaxy, tilt, gray, original 9 K dust amplitude and derivative")
    # Blind the fitter to the injected parameters by changing only the input
    # column. A translated distribution plus a foreground is added to the
    # measured residuals to retain their real noise pattern.
    injected = table.copy()
    injected_center, injected_scale = 2.717, 0.4
    temperatures = injected_center + injected_scale * base.offsets
    injected[:, 2] += np.sum(planck(base.frequency[:, None], temperatures) * base.weights,
                             axis=1) - base.reference + 0.35 * table[:, 4]
    recovery = ForwardFit(injected, all_channels)
    scale_fit = minimize_scalar(lambda s: recovery.profile(s)[0], bounds=(0, 1), method="bounded")
    _, center_fit = recovery.profile(scale_fit.x)
    print(f"Injection on FIRAS residuals, width {injected_scale*base.std:.6f} K recovered "
          f"{scale_fit.x*base.std:.6f} K; mean {injected_center:.6f} K recovered {center_fit:.6f} K")
    assert abs(scale_fit.x - injected_scale) < .01 and abs(center_fit - injected_center) < .001
    # Explore the continuous family T = center + s*(T_published - mean),
    # with zero width as the single-temperature endpoint. Report the connected
    # interval from zero, checking the profile minimum on a preliminary grid.
    for label, model in [("Galaxy", base), ("Galaxy, tilt", ForwardFit(table, all_channels, tilt=True))]:
        grid = np.linspace(0, 1, 101)
        scores = np.array([model.profile(s)[0] for s in grid])
        idx = int(np.argmin(scores))
        lo, hi = grid[max(0, idx-1)], grid[min(len(grid)-1, idx+1)]
        opt = minimize_scalar(lambda s: model.profile(s)[0], bounds=(lo, hi), method="bounded")
        minimum = min(scores[idx], opt.fun)
        admitted = np.flatnonzero(scores <= minimum + 2.71)
        assert np.array_equal(admitted, np.arange(admitted[-1]+1))
        upper = brentq(lambda s: model.profile(s)[0]-minimum-2.71,
                       grid[admitted[-1]], grid[admitted[-1]+1])
        print(f"Profile threshold, {label}: rms <= {upper*model.std:.7f} K")
    if args.plot:
        plot(args.plot, base, table)


if __name__ == "__main__":
    main()
