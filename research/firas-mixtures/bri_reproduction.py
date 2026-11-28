"""Re-solve the three-wavelength inversion of Konar, Bose & Paul (2021).

Run python3 -B research/firas-mixtures/bri_reproduction.py with NumPy and SciPy.

The ansatz of their Eq. (10), alpha(T) = k1 exp(-k2 t^2) sinh(k3^2 t) with
t = (T - 1)/5, equals a Gaussian in T times 1 - exp(-2 k3^2 t). When the centre lies
many widths above 1 K, as in every published row, it is Gaussian. Its standard deviation is
5/sqrt(2 k2) and its centre is 1 + 5 k3^2/(2 k2). Their Eqs. (3)-(7) give the
dimensionless occupation G(nu) = integral of alpha(T)/(exp(h nu/kT) - 1) dT.
Their Table 3 lists the input intensities I(lambda) and Table 2 the solutions.

Checks:
 1. The Table 3 inputs equal a 2.725 K blackbody rounded to three figures.
 2. The published Table 2 solutions do not reproduce those inputs.
 3. Exact solutions: zero width for a perfect blackbody, variances of either
    sign from the rounded inputs, and no width above 0.03 K from unrounded FIRAS data.
 4. The noise floor of a single triplet at the quoted FIRAS precision.
 5. The limit on any physical spread from the full released spectrum.
"""
import itertools

import numpy as np
from scipy.constants import c, h, k
from scipy.linalg import toeplitz
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.special import roots_hermite, roots_legendre

from fit_mixtures import CORRELATION, DATA, Spectrum, planck

T0 = 2.725
# Konar, Bose & Paul (2021), Table 3, "Original (COBE)", 1e-10 W m^-2 um^-1 sr^-1.
TABLE3 = {612: 2.49, 711: 3.9, 816: 5.11, 918: 5.82, 1049: 6.15, 1224: 5.88,
          1468: 4.92, 1835: 3.41, 2451: 1.77}
# Table 2: wavelength triplets (um) and (k1, k2, k3).
TABLE2 = [((1049, 1224, 1468), (2.299e-16, 327.813, 14.884)),
          ((918, 1224, 1468), (2.811e-16, 331.555, 14.909)),
          ((918, 2451, 1468), (2.136e-16, 331.808, 14.938)),
          ((1049, 2451, 1468), (2.290e-16, 324.566, 14.846))]
FIXSEN_Y95 = 1.5e-5  # Fixsen et al. (1996), |y| < 1.5e-5 at 95% confidence

HX, HW = roots_hermite(96)
LX, LW = roots_legendre(6000)
TT, WT = 0.5 * (LX + 1), 0.5 * LW


def occupation(lam_um, temperature):
    nu = c / (np.asarray(lam_um, float) * 1e-6)
    with np.errstate(over='ignore'):  # exp overflow at very low T gives occupation 0
        return 1 / np.expm1(h * nu / (k * temperature))


def b_lambda(lam_um, temperature):
    """Planck B_lambda in 1e-10 W m^-2 um^-1 sr^-1."""
    lam = np.asarray(lam_um, float) * 1e-6
    return 2 * h * c**2 / lam**5 * occupation(lam_um, temperature) * 1e4


def occupation_from_table(lam_um, intensity):
    """G = c^2 W / (2 h nu^3), with W dnu = -I dlambda (their Eq. 13)."""
    lam = np.asarray(lam_um, float) * 1e-6
    return np.asarray(intensity, float) * 1e-4 * lam**5 / (2 * h * c**2)


def g_ansatz(params, lams):
    """Their Eqs. (6), (7) and (10), evaluated in log space to avoid overflow."""
    k1, k2, k3 = params
    x = k3**2 * TT
    log_sinh = x + np.log1p(-np.exp(-2 * x)) - np.log(2)
    a = np.exp(np.log(k1) - k2 * TT**2 + log_sinh)
    kernel = 5.0 * occupation(np.asarray(lams)[:, None], 1 + 5 * TT[None, :])
    return kernel @ (WT * a)


def g_gauss(norm, centre, width, lams):
    temps = centre + np.sqrt(2) * width * HX
    return norm * (occupation(np.asarray(lams)[:, None], temps[None, :]) @ HW) / np.sqrt(np.pi)


def solve_gauss(target, lams):
    """Exact solve for a Gaussian of norm N, centre Tc and width s >= 0."""
    best = None
    for s0 in (0.3, 0.2, 0.1, 0.03, 0.01):
        fit = least_squares(lambda p: g_gauss(np.exp(p[0]), p[1], p[2], lams) / target - 1,
                            [0.0, 2.7, s0], xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if best is None or fit.cost < best.cost:
            best = fit
    return np.exp(best.x[0]), best.x[1], abs(best.x[2]), float(np.max(abs(best.fun)))


def gauss_to_k(norm, centre, width):
    k2 = 12.5 / width**2
    t0 = (centre - 1) / 5
    k1 = 2 * norm / (np.sqrt(2 * np.pi) * width) * np.exp(-k2 * t0**2)
    return k1, k2, np.sqrt(2 * k2 * t0)


def variance_coefficients(lams):
    """Linear map from relative input errors to the solved variance about T0.

    N [n + dT n' + v n''/2] = n (1 + delta) at first order in (dN, dT, v)."""
    e = 1e-3
    n0 = occupation(lams, T0)
    n1 = (occupation(lams, T0 + e) - occupation(lams, T0 - e)) / (2 * e)
    n2 = (occupation(lams, T0 + e) - 2 * n0 + occupation(lams, T0 - e)) / e**2
    design = np.column_stack([n0, n1, 0.5 * n2])
    return np.linalg.inv(design)[2] * n0


def main():
    print('1. Table 3 inputs relative to a 2.725 K blackbody')
    ratio = {lam: v / b_lambda(lam, T0) for lam, v in TABLE3.items()}
    for lam, r in ratio.items():
        print(f'   {lam:5d} um  {TABLE3[lam]:5.3g}  blackbody {b_lambda(lam, T0):.5f}  ratio - 1 = {r - 1:+.5f}')
    assert max(abs(r - 1) for r in ratio.values()) < 0.0018
    # Each tabulated value equals the 2.725 K blackbody rounded to the printed figures.
    for lam, v in TABLE3.items():
        digits = len(str(v).replace('.', '').lstrip('0'))
        assert float(f'{b_lambda(lam, T0):.{digits}g}') == v

    print('2. Published Table 2 solutions evaluated at their own triplets')
    misses = []
    for lams, params in TABLE2:
        target = occupation_from_table(lams, [TABLE3[l] for l in lams])
        miss = g_ansatz(params, lams) / target - 1
        misses.extend(miss)
        width = np.sqrt(12.5 / params[1])
        centre = 1 + 5 * params[2]**2 / (2 * params[1])
        print(f'   {lams}: width {width:.4f} K, centre {centre:.4f} K, '
              f'model / input - 1 = {np.array2string(100 * miss, precision=2)} %')
    assert -0.0210 < min(misses) and max(misses) < -0.0075
    # Neither a coarse integration grid nor rounded physical constants explains the miss.
    for npts in (21, 51):
        t = np.linspace(0, 1, npts)
        worst = 0.0
        for lams, (k1, k2, k3) in TABLE2:
            target = occupation_from_table(lams, [TABLE3[l] for l in lams])
            integrand = (5.0 * occupation(np.asarray(lams)[:, None], 1 + 5 * t[None, :])
                         * k1 * np.exp(-k2 * t**2) * np.sinh(k3**2 * t))
            worst = max(worst, np.max(abs(np.trapezoid(integrand, t, axis=1) / target - 1)))
        print(f'   {npts}-point trapezoid integration: largest |model / input - 1| = {100 * worst:.2f} %')
        assert worst > 0.02
    hr, kr, cr = 6.626e-34, 1.38e-23, 3e8
    worst = 0.0
    for lams, (k1, k2, k3) in TABLE2:
        lam = np.asarray(lams, float) * 1e-6
        target = np.array([TABLE3[l] for l in lams]) * 1e-4 * lam**5 / (2 * hr * cr**2)
        x = k3**2 * TT
        a = np.exp(np.log(k1) - k2 * TT**2 + x + np.log1p(-np.exp(-2 * x)) - np.log(2))
        kern = 5.0 / np.expm1(hr * cr / (lam[:, None] * kr * (1 + 5 * TT[None, :])))
        worst = max(worst, np.max(abs(kern @ (WT * a) / target - 1)))
    print(f'   rounded constants h = 6.626e-34, k = 1.38e-23, c = 3e8: largest miss {100 * worst:.2f} %')
    assert worst > 0.015
    wave, _, _, error, _ = np.loadtxt(DATA).T
    rel_err = {lam: error[int(np.argmin(abs(wave - 1e4 / lam)))] /
               planck(wave[int(np.argmin(abs(wave - 1e4 / lam)))] * 100 * c, T0) for lam in TABLE3}
    ratios = [abs(m) / rel_err[l] for (lams, _), ms in
              zip(TABLE2, np.reshape(misses, (4, 3))) for l, m in zip(lams, ms)]
    print(f'   misses are {min(ratios):.0f} to {max(ratios):.0f} times the quoted FIRAS errors '
          f'and at least {min(abs(np.array(misses))) / 0.0018:.1f} times the input rounding')
    # Half a unit in the last printed digit of k3 rescales all three predictions together
    # by about 0.5%. Refitting k1 removes any common scale; the shape mismatch remains.
    shape = []
    for (lams, (k1, k2, k3)), ms in zip(TABLE2, np.reshape(misses, (4, 3))):
        r = 1 + ms
        shape.append((r.max() - r.min()) / (r.max() + r.min()))  # minimax after rescaling
        scale = np.max(abs(g_ansatz((k1, k2, k3 + 0.0005), lams) /
                           g_ansatz((k1, k2, k3), lams) - 1))
        print(f'   {lams}: k3 printing changes the scale by {100 * scale:.2f} %; '
              f'with k1 refitted the largest miss is {100 * shape[-1]:.2f} %')
    assert min(shape) > 0.0018


    print('3. Exact solutions of the same three-equation systems')
    for label, source in [('perfect 2.725 K blackbody', lambda l: b_lambda(l, T0)),
                          ('Table 3 inputs', lambda l: TABLE3[l])]:
        print(f'   {label}')
        for lams, params in TABLE2:
            lams = np.array(lams, float)
            target = occupation_from_table(lams, [source(l) for l in lams])
            norm, centre, width, resid = solve_gauss(target, lams)
            variance = variance_coefficients(lams) @ (target / occupation(lams, T0) - 1)
            line = (f'     {tuple(int(l) for l in lams)}: linear variance {variance:+.5f} K^2; ')
            if resid < 1e-10 and width > 1e-3:
                k_params = gauss_to_k(norm, centre, width)
                closure = np.max(abs(g_ansatz(k_params, lams) / target - 1))
                assert closure < 1e-7  # the Gaussian solution also solves Eq. (10)
                line += (f'solution width {width:.4f} K, centre {centre:.4f} K, k2 {k_params[1]:.1f}, '
                         f'Eq. (10) closure {closure:.0e}')
            elif label.startswith('perfect'):
                assert width < 1e-4 and abs(centre - T0) < 1e-9 and abs(norm - 1) < 1e-9
                line += f'width {width:.1e} K (exact solution is zero width), centre {centre:.6f} K'
            else:
                assert variance < 0 and resid > 1e-4
                line += f'no real width; best residual {resid:.1e} at zero width'
            print(line)

    print('   unrounded FIRAS intensities at the same five channels (2.725 K reference + residual)')
    wave_all, _, resid_all, _, _ = np.loadtxt(DATA).T
    for lams, params in TABLE2:
        rows = [int(np.argmin(abs(wave_all - 1e4 / l))) for l in lams]
        lam_exact = 1e4 / wave_all[rows]
        nu = wave_all[rows] * 100 * c
        target = occupation(lam_exact, T0) + resid_all[rows] * 1e-23 * c**2 / (2 * h * nu**3)
        norm, centre, width, resid_fit = solve_gauss(target, lam_exact)
        variance = variance_coefficients(lam_exact) @ (target / occupation(lam_exact, T0) - 1)
        ratio = 1 + (g_ansatz(params, lam_exact) / target - 1)
        shape = (ratio.max() - ratio.min()) / (ratio.max() + ratio.min())
        if variance < 0:
            assert resid_fit > 1e-6
            found = f'no real width; best residual {resid_fit:.1e} at zero width'
        else:
            assert resid_fit < 1e-10 and width < 0.03
            found = f'solution width {width:.4f} K, centre {centre:.4f} K'
        print(f'     {lams}: linear variance {variance:+.2e} K^2; {found}; published solution misses '
              f'these inputs by {100 * (ratio.min() - 1):.2f} to {100 * (ratio.max() - 1):.2f} % '
              f'({100 * shape:.2f} % after refitting k1)')
        assert shape > 0.0018

    print('   FIRAS intensities per unit frequency, with G formed at the printed integer wavelengths')
    widths = []
    for lams, _ in TABLE2:
        rows = [int(np.argmin(abs(wave_all - 1e4 / l))) for l in lams]
        lam_int = np.array(lams, float)
        inu = (planck(wave_all[rows] * 100 * c, T0) + resid_all[rows]) * 1e-23
        target = inu * c**2 / (2 * h * (c / (lam_int * 1e-6))**3)
        norm, centre, width, resid_fit = solve_gauss(target, lam_int)
        assert resid_fit < 1e-10 and width < 0.13
        widths.append(width)
    print(f'     widths {np.array2string(np.array(widths), precision=4)} K')
    print('   largest width for any inputs that round to the printed Table 3 values')
    corner_max = []
    for lams, _ in TABLE2:
        lam = np.array(lams, float)
        coef = variance_coefficients(lam)
        best_v, best_vals = -np.inf, None
        for signs in itertools.product((-1, 0, 1), repeat=3):
            vals = [TABLE3[l] + sg * (0.05 if l == 711 else 0.005) for l, sg in zip(lams, signs)]
            target = occupation_from_table(lam, vals)
            v_lin = coef @ (target / occupation(lam, T0) - 1)
            if v_lin > best_v:
                best_v, best_vals = v_lin, vals
        norm, centre, width, resid_fit = solve_gauss(occupation_from_table(lam, best_vals), lam)
        assert resid_fit < 1e-10
        corner_max.append(width)
        print(f'     {lams}: at most {width:.4f} K')
    assert corner_max[1] < 0.14 and corner_max[2] < 0.165 < 0.194
    print('   Under every reading of the inputs, the widths scatter between triplets; the second and third cannot reach 0.194 K.')

    print('4. Noise floor of one triplet at the quoted FIRAS precision')
    wave, _, _, error, _ = np.loadtxt(DATA).T
    covariance = toeplitz(CORRELATION) * np.outer(error, error)
    for lams, _ in TABLE2:
        lams = np.array(lams, float)
        rows = [int(np.argmin(abs(wave - 1e4 / l))) for l in lams]
        intensity = planck(wave[rows] * 100 * c, T0)
        rel = covariance[np.ix_(rows, rows)] / np.outer(intensity, intensity)
        coef = variance_coefficients(lams)
        sd = np.sqrt(coef @ rel @ coef)
        print(f'   {tuple(int(l) for l in lams)}: dv/d(delta) = {np.array2string(coef, precision=1)} K^2, '
              f'sd(v) = {sd:.2e} K^2, sqrt = {np.sqrt(sd):.4f} K')

    print('5. Full released spectrum, any small physical spread (y = sigma^2 / 2T^2)')
    spec = Spectrum()
    cols = spec.project(spec.whiten(np.column_stack([spec.temp_shape, spec.y_shape])))
    params = np.linalg.lstsq(cols, spec.project(spec.residual), rcond=None)[0]
    y, y_err = params[1], np.sqrt(np.linalg.inv(cols.T @ cols)[1, 1])
    v, v_err = 2 * T0**2 * y, 2 * T0**2 * y_err
    limit = np.sqrt(v + 1.645 * v_err)
    print(f'   y = ({1e6 * y:.3f} +/- {1e6 * y_err:.3f}) x 1e-6; variance {v:+.2e} +/- {v_err:.2e} K^2; '
          f'one-sided 95% rms < {limit:.4f} K')
    print(f'   Fixsen et al. |y| < 1.5e-5 gives rms < {T0 * np.sqrt(2 * FIXSEN_Y95):.4f} K')
    # y = sigma^2 / 2T^2 needs a narrow distribution. Two-temperature mixtures show how far
    # the rms limit moves when a small fraction sits far from the mean.
    print('   rms limit for a minority component at another temperature (delta chi2 = 2.71):')
    limits = []
    for contrast in (0.01, 0.1, 0.3, 1.2, -0.1, -0.3, 1.0 / T0 - 1):
        def profile(frac):
            centre = T0 / (1 + frac * contrast)
            return minimize_scalar(lambda t: spec.score(t, frac, contrast), bounds=(centre - .04, centre + .04),
                                   method='bounded', options={'xatol': 1e-13}).fun
        base = profile(0.0)
        grid = np.geomspace(1e-9, 0.5, 200)
        above = np.argmax(np.array([profile(f) for f in grid]) - base > 2.71)
        frac = brentq(lambda f: profile(f) - base - 2.71, grid[above - 1], grid[above])
        rms = abs(contrast) * T0 * np.sqrt(frac * (1 - frac)) / (1 + frac * contrast)
        limits.append(rms)
        print(f'     component at {T0 * (1 + contrast):.3f} K: weight < {frac:.2e}, rms < {rms:.4f} K')
    assert 0.0085 < min(limits) and max(limits) < 0.0155  # the cold end, 1 K, is the loosest
    for width, mean, label in [(0.195, 2.69, 'Konar et al. 2021'), (0.0195, 2.729, 'Pushp et al. 2026')]:
        y_w = width**2 / (2 * mean**2)
        print(f'   {label}: width {width} K -> y = {y_w:.2e}, {(y_w - y) / y_err:.0f} standard errors from the fit')


def branch_search(starts=300, seed=1):
    """Multi-start search of the full Eq. (10) family, including non-Gaussian shapes."""
    global TT, WT
    saved = TT, WT
    x, w = roots_legendre(1500)
    TT, WT = 0.5 * (x + 1), 0.5 * w
    rng = np.random.default_rng(seed)
    print(f'6. Multi-start search of the full Eq. (10) family ({starts} starts per triplet)')
    with np.errstate(all='ignore'):
        for lams, _ in TABLE2:
            lams = np.array(lams, float)
            target = occupation_from_table(lams, [TABLE3[l] for l in lams])

            def resid(p):
                val = g_ansatz((np.exp(p[0]), np.exp(p[1]), p[2]), lams)
                return np.where(np.isfinite(val), val / target - 1, 1e3)

            found = set()
            for _ in range(starts):
                log_k2 = rng.uniform(np.log(0.5), np.log(3000))
                k2 = np.exp(log_k2)
                k3 = np.sqrt(2 * k2 * rng.uniform(0.05, 0.95)) * rng.uniform(0.5, 1.5)
                g = g_ansatz((1.0, k2, k3), lams)
                ok = np.all(np.isfinite(g)) and np.all(g > 0)
                log_k1 = np.log(np.median(target / g)) if ok else 0.0
                fit = least_squares(resid, [log_k1, log_k2, k3], max_nfev=400,
                                    xtol=1e-14, ftol=1e-14, gtol=1e-14)
                if np.max(abs(fit.fun)) < 1e-9:
                    k1, k2, k3 = np.exp(fit.x[0]), np.exp(fit.x[1]), fit.x[2]
                    temps = 1 + 5 * TT
                    xs = k3**2 * TT
                    a = np.exp(np.log(k1) - k2 * TT**2 + xs + np.log1p(-np.exp(-2 * xs)) - np.log(2))
                    m0 = WT @ a
                    mean = WT @ (a * temps) / m0
                    found.add((round(float(np.sqrt(WT @ (a * (temps - mean)**2) / m0)), 4),
                               round(float(mean), 4)))
            print(f'   {tuple(int(l) for l in lams)}: distinct exact solutions (width, mean) {sorted(found)}')
    TT, WT = saved


if __name__ == '__main__':
    import sys
    main()
    if '--branches' in sys.argv:
        branch_search()
