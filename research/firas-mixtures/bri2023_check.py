"""Checks of Dhal & Paul, Sci. Rep. 13, 3316 (2023).

Run python3 -B research/firas-mixtures/bri2023_check.py with NumPy and SciPy.

Their Eq. (7)/(10) ansatz z(t) = m exp(-(t - n)^2 / p^2), t = (T - 1)/5, is a Gaussian
in T with standard deviation 5 p / sqrt(2) K, centre 1 + 5 n K and integral
5 m p sqrt(pi). Their Eq. (8) gives G(nu) = integral of z(T)/(exp(h nu/kT) - 1) dT.
Their Table 1 lists the triplet frequencies (1e11 Hz) and m, n, p; Table 2 lists
original and reconstructed monopole intensities; Eqs. (12)-(15) give the
normalization 1.016, mean 2.740 K and variance 3.493e-4 K^2; and the text gives
y = 2.157e-5, mu = 1.208e-4 and a reduced chi-square of 1.55.
"""
import numpy as np
from scipy.constants import c, h, k
from scipy.linalg import cholesky, solve_triangular, toeplitz
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import roots_hermite, roots_legendre

from fit_mixtures import CORRELATION, DATA, HERE, planck

DIPOLE = HERE / 'fixsen1996_dipole_table3.txt'  # Fixsen et al. (1996), Table 3

T0 = 2.725
HX, HW = roots_hermite(96)
# Table 1: frequency triplet (1e11 Hz) -> (m, n, p)
TABLE1 = [((3.402, 3.54, 3.675), (21.432593364347, 0.346933782481, 0.005186207337232)),
          ((2.586, 2.724, 2.859), (22.407436083304, 0.347869646661, 0.004983003283835)),
          ((1.089, 1.224, 1.362), (30.933771151701, 0.348954457249, 0.003589324373322)),
          ((1.497, 1.635, 1.77), (15.32444593428, 0.34887929187, 0.007206065989433))]
# Table 2: frequency (1e10 Hz), original and reconstructed intensity (1e-18 W Hz^-1 m^-2 [sr^-1])
TABLE2 = [(6.81, 2.00723, 1.993), (9.54, 2.93024, 2.914), (12.24, 3.54081, 3.527),
          (17.7, 3.78901, 3.788), (21.78, 3.36278, 3.373), (27.24, 2.48239, 2.500),
          (36.75, 1.13568, 1.152), (44.91, 0.49223, 0.503), (51.72, 0.22644, 0.2329),
          (63.99, 0.04523, 0.0514)]
# Table 3 (dipole): frequency triplet (1e11 Hz) -> (m, n, p)
TABLE3D = [((3.402, 3.54, 3.675), (1.879960727754, 0.351772488661, 0.056329541255)),
           ((2.586, 2.724, 2.859), (1.43111413211, 0.349811525032, 0.077487885366)),
           ((1.089, 2.586, 3.402), (1.493990697668, 0.329975168162, 0.081457672699)),
           ((1.497, 1.635, 1.77), (1.406770742674, 0.347708368285, 0.081597126116))]
# Table 4: frequency (1e10 Hz), original and reconstructed dipole intensity (1e-21 W Hz^-1 m^-2 [sr^-1])
TABLE4 = [(6.81, 4.58, 4.27), (9.54, 7.70, 7.50), (12.24, 11.06, 10.69), (17.70, 15.34, 15.28),
          (21.78, 16.45, 16.28), (27.24, 14.90, 14.8), (36.75, 9.10, 9.04), (44.91, 4.92, 4.77),
          (51.72, 2.75, 2.52), (63.99, 0.45, 0.68)]


def occ(nu, T):
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        return 1 / np.expm1(h * nu / (k * T))


def gaussian_params(m, n, p):
    return 5 * m * p * np.sqrt(np.pi), 1 + 5 * n, 5 * p / np.sqrt(2)  # norm, centre, width


def g_gauss(norm, centre, width, nu):
    temps = centre + np.sqrt(2) * width * HX
    return norm * (occ(np.asarray(nu)[:, None], temps[None, :]) @ HW) / np.sqrt(np.pi)


def solve(target, nu):
    best = None
    for s0 in (0.05, 0.02, 0.01, 0.003):
        fit = least_squares(lambda q: g_gauss(np.exp(q[0]), q[1], q[2], nu) / target - 1,
                            [0.0, 2.73, s0], xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if best is None or fit.cost < best.cost:
            best = fit
    return np.exp(best.x[0]), best.x[1], abs(best.x[2]), float(np.max(abs(best.fun)))


def coefficients(nu):
    e = 1e-3
    n0, up, dn = occ(nu, T0), occ(nu, T0 + e), occ(nu, T0 - e)
    design = np.column_stack([n0, (up - dn) / (2 * e), 0.5 * (up - 2 * n0 + dn) / e**2])
    return np.linalg.inv(design)[2] * n0


def main():
    wave, sky, resid, err, gal = np.loadtxt(DATA).T
    nu_chan = wave * 100 * c
    cov = toeplitz(CORRELATION) * np.outer(err, err)
    rows = lambda nus: [int(np.argmin(abs(nu_chan - f))) for f in nus]

    print('1. Published Table 1 solutions')
    comps, robust = [], []
    for trip, (m, n, p) in TABLE1:
        nu = np.array(trip) * 1e11
        idx = rows(nu)
        # Input: released monopole spectrum (column 2, MJy/sr) at the printed frequencies.
        target = sky[idx] * 1e-20 * c**2 / (2 * h * nu**3)
        norm, centre, width = gaussian_params(m, n, p)
        comps.append((norm, centre, width))
        miss = g_gauss(norm, centre, width, nu) / target - 1
        target_ch = sky[idx] * 1e-20 * c**2 / (2 * h * nu_chan[idx]**3)
        miss_ch = g_gauss(norm, centre, width, nu_chan[idx]) / target_ch - 1
        print(f'   {trip}: channels {np.round(wave[idx], 2)} cm^-1; norm {norm:.4f}, centre {centre:.4f} K, '
              f'width {width:.4f} K; model / input - 1 = {np.array2string(1e4 * miss, precision=2)} x 1e-4 '
              f'(at channel freq: {np.array2string(1e4 * miss_ch, precision=2)} x 1e-4)')
        # The same test with the rounded constants implied by the printed frequencies (c = 3e8).
        hr, kr, cr = 6.626e-34, 1.38e-23, 3e8
        temps = centre + np.sqrt(2) * width * HX
        with np.errstate(over='ignore'):
            model_r = norm * ((1 / np.expm1(hr * nu[:, None] / (kr * temps[None, :]))) @ HW) / np.sqrt(np.pi)
        miss_r = model_r / (sky[idx] * 1e-20 * cr**2 / (2 * hr * nu**3)) - 1
        rel_err = err[idx] / (1000 * sky[idx])
        shapes = [(1 + q).max() - (1 + q).min() for q in (miss, miss_r)]
        shapes = [sh / (2 + q.max() + q.min()) for sh, q in zip(shapes, (miss, miss_r))]
        print(f'      rounded constants: {np.array2string(1e4 * miss_r, precision=2)} x 1e-4; in quoted errors '
              f'{np.array2string(miss / rel_err, precision=0)} (CODATA), {np.array2string(miss_r / rel_err, precision=0)} '
              f'(rounded); after refitting m: {1e4 * shapes[0]:.1f} and {1e4 * shapes[1]:.1f} x 1e-4 '
              f'= {min(shapes) / rel_err.max():.1f} x the largest quoted error')
        robust.append(min(np.max(abs(miss)), np.max(abs(miss_r))))
        assert min(shapes) / rel_err.max() > 2
    print(f'   largest miss under either set of constants, per triplet: {np.array2string(100 * np.array(robust), precision=2)} %')
    assert robust[1] > 0.009
    weights = np.array([c_[0] for c_ in comps])
    mean = sum(w * t for w, (_, t, _) in zip(weights, comps)) / weights.sum()
    var = sum(w * (s**2 + (t - mean)**2) for w, (_, t, s) in zip(weights, comps)) / weights.sum()
    print(f'   average: normalization 1/{weights.mean():.4f} = {1 / weights.mean():.3f}, '
          f'mean {mean:.4f} K, variance {var:.3e} K^2 (published 1.016, 2.740, 3.493e-4)')

    print('2. Exact solutions of the same triplets, and the noise floor')
    for trip, _ in TABLE1:
        nu = np.array(trip) * 1e11
        idx = rows(nu)
        coef = coefficients(nu)
        rel = cov[np.ix_(idx, idx)] / np.outer(planck(nu_chan[idx], T0), planck(nu_chan[idx], T0))
        for label, inten in [('released spectrum at printed frequencies', sky[idx] * 1e-20),
                             ('released spectrum at channel frequencies', None),
                             ('exact 2.725 K blackbody', 'bb')]:
            f = nu if inten is not None else nu_chan[idx]
            if isinstance(inten, str):
                target = occ(f, T0)
            else:
                target = (sky[idx] * 1e-20 if inten is None else inten) * c**2 / (2 * h * f**3)
            norm, centre, width, r = solve(target, f)
            v = coefficients(f) @ (target / occ(f, T0) - 1)
            status = f'width {width:.4f} K, centre {centre:.4f} K' if r < 1e-10 and width > 1e-4 else \
                (f'zero width, centre {centre:.5f} K' if r < 1e-10 else f'no real width (v < 0), residual {r:.0e}')
            print(f'   {trip} {label}: linear v {v:+.2e} K^2 -> {status}')
        coef_ch = coefficients(nu_chan[idx])
        print(f'   {trip}: |c| = {np.array2string(abs(coef), precision=1)} K^2 '
              f'(channel freq: {np.array2string(abs(coef_ch), precision=1)} K^2), '
              f'FIRAS-noise sd(v) = {np.sqrt(coef @ rel @ coef):.1e} K^2 (sqrt {np.sqrt(np.sqrt(coef @ rel @ coef)):.3f} K)')

    print('3. The published distribution against all 43 FIRAS channels')
    chol = cholesky(cov, lower=True)
    W = lambda x: solve_triangular(chol, x, lower=True)
    gal_w = W(gal)

    def spectrum(shift):
        # 1.016 x average of the four Gaussians, shifted by 'shift' K, in kJy/sr
        out = 0
        for norm, centre, width in comps:
            temps = centre + shift + np.sqrt(2) * width * HX
            out = out + norm * (planck(nu_chan[:, None], temps[None, :]) @ HW) / np.sqrt(np.pi)
        return out / weights.sum()  # normalized to unit integral

    def chi2(model):
        d = W(resid - (model - planck(nu_chan, T0)))
        a = (gal_w @ d) / (gal_w @ gal_w)
        r = d - a * gal_w
        return float(r @ r)

    def best(make):
        f = minimize_scalar(lambda s: chi2(make(s)), bounds=(-0.05, 0.05), method='bounded',
                            options={'xatol': 1e-12})
        return f.fun, f.x

    chi_pub = chi2(spectrum(0.0))
    chi_shift, s_best = best(spectrum)
    chi_bb, t_best = best(lambda s: planck(nu_chan, T0 + s))
    print(f'   as published (mean {mean:.4f} K): chi2 = {chi_pub:,.0f} for 43 channels')
    print(f'   mean refitted to {mean + s_best:.5f} K: chi2 = {chi_shift:.1f}; '
          f'single blackbody at {T0 + t_best:.5f} K: chi2 = {chi_bb:.2f}')
    peak = int(np.argmin(abs(wave - 5.45)))
    d_pub = resid[peak] - (spectrum(0.0)[peak] - planck(nu_chan[peak], T0))
    print(f'   at 1.835 mm the published distribution misses by {d_pub / 1000:+.3f} MJy/sr = '
          f'{d_pub / err[peak]:+.0f} quoted errors ({100 * d_pub / (1000 * sky[peak]):+.2f}%)')
    sigma = np.sqrt(var)
    y = sigma**2 / (2 * mean**2)
    print(f'   width {sigma:.4f} K -> y = {y:.2e} (published 2.157e-5); FIRAS 95% |y| < 1.5e-5; '
          f'published mu = 1.208e-4 against |mu| < 9e-5')

    print('4. Their Table 2 reconstruction with the quoted FIRAS errors')
    chi = 0.0
    for f10, orig, rec in TABLE2:
        i = int(np.argmin(abs(nu_chan - f10 * 1e10)))
        assert abs(sky[i] / 100 - orig) < 1e-6  # Table 2 "original" = released column 2
        chi += ((rec - orig) * 100 / (err[i] / 1000))**2
        print(f'   {f10:6.2f} x 1e10 Hz: reconstructed - original = {100 * (rec / orig - 1):+6.2f}% '
              f'= {(rec - orig) * 100 / (err[i] / 1000):+8.0f} quoted errors')
    print(f'   chi2 = {chi:,.0f} for 10 points (published reduced chi-square 1.55)')
    assert chi > 5e4
    # The tabulated reconstruction is a single-temperature curve, not an integral over the
    # distribution: (un-normalized area) x B(mean), with rounded constants at the printed frequencies.
    hr, kr, cr = 6.626e-34, 1.38e-23, 3e8
    worst = 0.0
    for f10, _, rec in TABLE2:
        nu = f10 * 1e10
        single = weights.mean() * 2 * hr * nu**3 / cr**2 / np.expm1(hr * nu / (kr * mean)) / 1e-18
        worst = max(worst, abs(single / rec - 1))
    print(f'   Table 2 reconstruction = {weights.mean():.4f} x B({mean:.4f} K) with rounded constants, '
          f'to within {100 * worst:.3f}% at all ten frequencies')
    assert worst < 1e-3
    # Digit-for-digit comparison: a single temperature against the integral over the
    # un-normalized distribution, both with rounded constants at the printed frequencies.
    hits = {'single temperature': 0, 'integral over the distribution': 0}
    for f10, _, rec in TABLE2:
        nu = f10 * 1e10
        digits = len(repr(rec).split('.')[1]) if rec != 2.5 else 3  # 2.500 is printed as 2.5 here
        planck_r = lambda temps: 2 * hr * nu**3 / cr**2 / np.expm1(hr * nu / (kr * temps)) / 1e-18
        single = weights.mean() * planck_r(mean)
        integral = np.mean([a * (planck_r(tc + np.sqrt(2) * sd * HX) @ HW) / np.sqrt(np.pi)
                            for a, tc, sd in comps])
        hits['single temperature'] += round(single, digits) == rec
        hits['integral over the distribution'] += round(integral, digits) == rec
    print(f'   printed digits reproduced in {hits["single temperature"]} of 10 rows by a single temperature, '
          f'and in {hits["integral over the distribution"]} of 10 by the integral over the distribution')
    assert hits['single temperature'] == 10

    print('5. Dipole: their Table 3 distribution, their Table 4 and the measured FIRAS dipole')
    dwave, dmeas, _, dunc = np.loadtxt(DIPOLE).T
    assert np.allclose(dwave, wave)
    t_amp = 3.369e-3

    def dbdt(nu, T):  # kJy/sr per K
        x = h * nu / (k * T)
        with np.errstate(over='ignore', invalid='ignore'):
            return np.nan_to_num(1e23 * 2 * h * nu**3 / c**2 * np.exp(x) / np.expm1(x)**2 * x / T)

    lx, lw = roots_legendre(4000)
    grid, gw = 1 + 2.5 * (lx + 1), 2.5 * lw
    alpha = np.mean([m * np.exp(-(((grid - 1) / 5 - n) / p)**2) for _, (m, n, p) in TABLE3D], axis=0)
    area = gw @ alpha
    alpha /= area
    dmean = gw @ (alpha * grid)
    dsd = np.sqrt(gw @ (alpha * (grid - dmean)**2))
    print(f'   Table 3 distribution: normalization 1/{area:.4f} = {1 / area:.3f}, mean {dmean:.4f} K, '
          f'standard deviation {dsd:.4f} K (published 0.996, 2.722, 0.270)')
    assert abs(dmean - 2.722) < 2e-3 and abs(dsd - 0.270) < 2e-3

    def spread(shift=0.0, scale=1.0, nu=nu_chan):
        temps = dmean + shift + scale * (grid - dmean)
        return (dbdt(np.atleast_1d(nu)[:, None], temps[None, :]) * alpha[None, :]) @ gw

    def spread_kinematic(shift=0.0, nu=nu_chan):
        # True kinematic boost weights each blackbody component by beta * T, i.e. T / T_mean.
        temps = dmean + shift + (grid - dmean)
        weights_kin = alpha * temps / (dmean + shift)
        return (dbdt(np.atleast_1d(nu)[:, None], temps[None, :]) * weights_kin[None, :]) @ gw

    worst_rec, worst_rec_chan, worst_pred = 0.0, 0.0, 0.0
    for f10, orig, rec in TABLE4:
        i = int(np.argmin(abs(wave * 3 - f10)))
        assert abs(dmeas[i] - 100 * orig) < 0.51  # Table 4 "original" = Fixsen Table 3 measurement
        # Compare at both printed frequencies (c = 3e8) and released FIRAS channel frequencies.
        doppler = t_amp * dbdt(f10 * 1e10, T0) / 100
        doppler_chan = t_amp * dbdt(nu_chan[i], T0) / 100
        pred = t_amp * spread(nu=f10 * 1e10)[0] / 100
        worst_rec = max(worst_rec, abs(rec / doppler - 1))
        worst_rec_chan = max(worst_rec_chan, abs(rec / doppler_chan - 1))
        worst_pred = max(worst_pred, abs(pred / rec - 1))
        print(f'   {f10:6.2f} x 1e10 Hz: measured {orig:5.2f} +/- {dunc[i] / 100:4.2f}; Table 4 reconstruction {rec:5.2f}; '
              f'from the Table 3 distribution {pred:5.2f}; single-T Doppler {doppler:5.2f} (channel freq {doppler_chan:5.2f})')
    print(f'   Table 4 reconstruction is within {100 * worst_rec:.2f}% of single-T Doppler (2.725 K) at printed frequencies '
          f'({100 * worst_rec_chan:.2f}% at released channel frequencies); Table 3 distribution predicts up to {100 * worst_pred:.0f}% more')
    assert worst_rec < 0.01 and worst_rec_chan < 0.015 and worst_pred > 0.25
    hr, kr, cr = 6.626e-34, 1.38e-23, 3e8
    worst = 0.0
    for f10, _, rec in TABLE4:
        nu = f10 * 1e10
        x = hr * nu / (kr * dmean)
        single = t_amp * area * 2 * hr * nu**3 / cr**2 * np.exp(x) / np.expm1(x)**2 * x / dmean / 1e-21
        worst = max(worst, abs(single - rec))
    print(f'   Table 4 reconstruction = {area:.4f} x T_amp dB/dT({dmean:.4f} K) with rounded constants, '
          f'to within {worst:.3f} table units at all ten frequencies')
    assert worst < 0.006

    def chi_amp(shape):
        amp = (shape / dunc**2) @ dmeas / ((shape / dunc**2) @ shape)
        r = (dmeas - amp * shape) / dunc
        return float(r @ r), amp

    chi_fixed = chi_amp(dbdt(nu_chan, T0))[0]
    free = minimize_scalar(lambda t: chi_amp(dbdt(nu_chan, t))[0], bounds=(2.5, 3.0), method='bounded')
    chi_pub = chi_amp(spread())[0]
    chi_pub_kin = chi_amp(spread_kinematic())[0]
    refit = minimize_scalar(lambda sft: chi_amp(spread(sft))[0], bounds=(-0.5, 0.5), method='bounded')
    refit_kin = minimize_scalar(lambda sft: chi_amp(spread_kinematic(sft))[0], bounds=(-0.5, 0.5), method='bounded')
    print(f'   chi2 on the 43 measured dipole channels (diagonal errors, amplitude free): single temperature '
          f'2.725 K {chi_fixed:.1f}; temperature fitted {free.fun:.1f} at {free.x:.4f} K; published distribution '
          f'{chi_pub:.1f} (with kinematic T/T_mean factor: {chi_pub_kin:.1f}); distribution with mean refitted '
          f'{refit.fun:.1f} at {dmean + refit.x:.4f} K (kinematic: {refit_kin.fun:.1f} at {dmean + refit_kin.x:.4f} K)')
    assert chi_pub_kin > 700
    dchol = cholesky(toeplitz(CORRELATION) * np.outer(dunc, dunc), lower=True)

    def chi_cov(shape):
        sw, yw = solve_triangular(dchol, shape, lower=True), solve_triangular(dchol, dmeas, lower=True)
        r = yw - (sw @ yw) / (sw @ sw) * sw
        return float(r @ r)

    free_c = minimize_scalar(lambda t: chi_cov(dbdt(nu_chan, t)), bounds=(2.5, 3.0), method='bounded')
    refit_c = minimize_scalar(lambda sft: chi_cov(spread(sft)), bounds=(-0.5, 0.5), method='bounded')
    print(f'   the same with the channel correlations of Fixsen et al. section 3.3: {chi_cov(dbdt(nu_chan, T0)):.1f}; '
          f'{free_c.fun:.1f} at {free_c.x:.4f} K; {chi_cov(spread()):.1f}; {refit_c.fun:.1f} at {dmean + refit_c.x:.4f} K')
    e = 1e-3
    b1 = dbdt(nu_chan, T0)
    b2 = (dbdt(nu_chan, T0 + e) - dbdt(nu_chan, T0 - e)) / (2 * e)
    b3 = (dbdt(nu_chan, T0 + e) - 2 * b1 + dbdt(nu_chan, T0 - e)) / e**2
    # Linear fit with temperature free: par = [A, A*dT, A*(v + dT^2)]
    design3 = np.column_stack([b1, b2, 0.5 * b3]) / dunc[:, None]
    par3 = np.linalg.lstsq(design3, dmeas / dunc, rcond=None)[0]
    cov3 = np.linalg.inv(design3.T @ design3)
    m2 = par3[2] / par3[0]
    j_m2 = np.array([-par3[2] / par3[0]**2, 0.0, 1.0 / par3[0]])
    s_m2 = float(np.sqrt(j_m2 @ cov3 @ j_m2))
    v_cen = m2 - (par3[1] / par3[0])**2
    j_vcen = np.array([-par3[2] / par3[0]**2 + 2 * par3[1]**2 / par3[0]**3,
                       -2 * par3[1] / par3[0]**2, 1.0 / par3[0]])
    s_vcen = float(np.sqrt(j_vcen @ cov3 @ j_vcen))
    print(f'   linear variance fit, temperature free: central v = {v_cen:+.4f} +/- {s_vcen:.4f} K^2 '
          f'(uncentred v + dT^2 about 2.725 K = {m2:+.4f} +/- {s_m2:.4f} K^2)')
    design2 = np.column_stack([b1, 0.5 * b3]) / dunc[:, None]
    par2 = np.linalg.lstsq(design2, dmeas / dunc, rcond=None)[0]
    cov2 = np.linalg.inv(design2.T @ design2)
    j2 = np.array([-par2[1] / par2[0]**2, 1.0 / par2[0]])
    print(f'   linear variance fit, temperature fixed at 2.725 K: v = {par2[1] / par2[0]:+.4f} +/- {np.sqrt(j2 @ cov2 @ j2):.4f} K^2')
    assert chi_pub > chi_fixed > free.fun > refit.fun
    # Low-frequency excess: lowest 5 channels (68-122 GHz), synchrotron/free-free power law, and constant offset.
    hi = wave >= 4.5
    free_hi = minimize_scalar(lambda t: float(np.sum(((dmeas[hi] - ((dbdt(nu_chan[hi], t) / dunc[hi]**2) @ dmeas[hi] /
                              ((dbdt(nu_chan[hi], t) / dunc[hi]**2) @ dbdt(nu_chan[hi], t))) * dbdt(nu_chan[hi], t)) / dunc[hi])**2)),
                              bounds=(2.5, 3.0), method='bounded')
    print(f'   excluding lowest 5 channels (38 channels >= 4.54 cm^-1): single-T chi2 = {free_hi.fun:.1f} at {free_hi.x:.4f} K')
    for fg_label, fg_cols in [('2.725 K + synchrotron/free-free (nu^-0.8)', [b1, wave**(-0.8)]),
                              ('2.725 K + nu^-0.8 + Galactic dust', [b1, wave**(-0.8), gal])]:
        dfg = np.column_stack(fg_cols) / dunc[:, None]
        pfg = np.linalg.lstsq(dfg, dmeas / dunc, rcond=None)[0]
        chi_fg = float(np.sum((dmeas / dunc - dfg @ pfg)**2))
        print(f'   fit with {fg_label}: chi2 = {chi_fg:.1f}')
        assert chi_fg < refit.fun
    offset_chi = None
    for label, cols in [('temperature and a constant offset', [b1, b2, np.ones_like(b1)]),
                        ('temperature, offset and variance', [b1, b2, np.ones_like(b1), 0.5 * b3])]:
        design = np.column_stack(cols) / dunc[:, None]
        par = np.linalg.lstsq(design, dmeas / dunc, rcond=None)[0]
        cov_p = np.linalg.inv(design.T @ design)
        chi_o = float(np.sum((dmeas / dunc - design @ par)**2))
        extra = (f'; v = {par[3] / par[0]:+.3f} +/- {np.sqrt(cov_p[3, 3]) / par[0]:.3f} K^2' if len(cols) == 4 else '')
        print(f'   fit with {label}: chi2 = {chi_o:.1f}, offset {par[2]:.1f} +/- {np.sqrt(cov_p[2, 2]):.1f} kJy/sr{extra}')
        offset_chi = chi_o if offset_chi is None else offset_chi
    assert offset_chi < refit.fun


if __name__ == '__main__':
    main()
