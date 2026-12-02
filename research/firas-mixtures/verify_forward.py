"""Check the published-width test by adaptive integration and a simultaneous fit.

Uses NumPy/SciPy when available and falls back automatically to pure Python 3
standard library (Cholesky + composite Simpson + Gauss-Newton) in minimal
air-gapped verification containers.
"""
from hashlib import sha256
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
STD_DATA = HERE / "firas_monopole_spec_v1.txt"
STD_DIGEST = "df793c3dca09ebfa7dbc5aa0ec1951daa8884431bc30eff28a710d7516cf50fa"
STD_CORR = [
    1, .176, -.203, .145, .077, -.005, -.022, .032, .053, .025, -.003, .007,
    .029, .029, .003, -.002, .016, .020, .011, .002, .007, .011, .009, .003,
    -.004, -.001, .003, .003, -.001, -.003, .000, .003, .009, .015, .008, .003,
    -.002, .000, -.006, -.006, .000, .002, .008,
]
STD_PARAMS = [
    (2.299e-16, 327.813, 14.884),
    (2.811e-16, 331.555, 14.909),
    (2.136e-16, 331.808, 14.938),
    (2.290e-16, 324.566, 14.846),
]
# Exact 2019 SI constants matching scipy.constants (c, h, k)
C_SI = 299792458.0
H_SI = 6.62607015e-34
K_SI = 1.380649e-23


def _run_stdlib():
    if sha256(STD_DATA.read_bytes()).hexdigest() != STD_DIGEST:
        raise ValueError("The input differs from the identified NASA spectrum.")
    rows = []
    for line in STD_DATA.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        rows.append([float(x) for x in s.split()])

    def dens_scalar(temp):
        t = (temp - 1.0) / 5.0
        return 0.982 * sum(a * math.exp(-b * t * t) * math.sinh(d * d * t) for a, b, d in STD_PARAMS) / 4.0

    # Composite Simpson rule on [1, 6] with N = 600 even subintervals
    n_simp = 600
    h_step = 5.0 / n_simp
    ts = [1.0 + i * h_step for i in range(n_simp + 1)]
    ws = [h_step / 3.0 * (1 if i in (0, n_simp) else (4 if i % 2 == 1 else 2)) for i in range(n_simp + 1)]
    ds = [dens_scalar(t) for t in ts]
    integral = sum(w * d for w, d in zip(ws, ds))
    mean = sum(w * t * d for w, t, d in zip(ws, ts, ds)) / integral
    norm_weights = [w * d / integral for w, d in zip(ws, ds)]

    def cholesky_lower(mat):
        n = len(mat)
        L = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                acc = mat[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
                L[i][j] = math.sqrt(acc) if i == j else acc / L[j][j]
        return L

    def forward_sub(L, b):
        y = [0.0] * len(b)
        for i in range(len(b)):
            y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
        return y

    def verify_std(indices, full_width, expected):
        m = len(indices)
        wave = [rows[i][0] for i in indices]
        sky = [rows[i][1] for i in indices]
        res_data = [rows[i][2] for i in indices]
        err = [rows[i][3] for i in indices]
        gal = [rows[i][4] for i in indices]

        cov = [[STD_CORR[abs(indices[i] - indices[j])] * err[i] * err[j] for j in range(m)] for i in range(m)]
        L = cholesky_lower(cov)

        freq = [w * 100.0 * C_SI for w in wave]
        amp = [2.0 * H_SI * (f ** 3) / (C_SI ** 2) * 1e23 for f in freq]
        th = [H_SI * f / K_SI for f in freq]
        ref_bb = [amp[i] / math.expm1(th[i] / 2.725) for i in range(m)]

        def pred_vec(center, fg):
            out = []
            shift = center - mean
            for i in range(m):
                if full_width:
                    inten = sum(nw * (amp[i] / math.expm1(th[i] / (t + shift))) for nw, t in zip(norm_weights, ts))
                else:
                    inten = amp[i] / math.expm1(th[i] / center)
                out.append(inten - ref_bb[i] + fg * gal[i] - res_data[i])
            return out

        center, fg = 2.72, 0.0
        eps = 1e-7
        for _ in range(12):
            raw_r = pred_vec(center, fg)
            f0 = forward_sub(L, raw_r)
            fc = forward_sub(L, pred_vec(center + eps, fg))
            ff = forward_sub(L, pred_vec(center, fg + eps))
            j0 = [(fc[i] - f0[i]) / eps for i in range(m)]
            j1 = [(ff[i] - f0[i]) / eps for i in range(m)]
            a00 = sum(x * x for x in j0)
            a01 = sum(x * y for x, y in zip(j0, j1))
            a11 = sum(y * y for y in j1)
            b0 = -sum(x * r for x, r in zip(j0, f0))
            b1 = -sum(y * r for y, r in zip(j1, f0))
            det = a00 * a11 - a01 * a01
            dc = (a11 * b0 - a01 * b1) / det
            df = (-a01 * b0 + a00 * b1) / det
            center += dc
            fg += df
            if abs(dc) < 1e-13 and abs(df) < 1e-13:
                break

        raw_r = pred_vec(center, fg)
        w_res = forward_sub(L, raw_r)
        stat = sum(x * x for x in w_res)
        print(f"{m} channels, published width={full_width}, chi2={stat:.5f}")
        if abs(stat - expected) > 0.02:
            raise AssertionError(f"Fit disagrees with manuscript value {expected}: got {stat}")
        if m == 38:
            chan_res = [-x for x in raw_r]
            row = wave.index(5.45)
            expected_example = 2732.367 if full_width else -6.944
            expected_median = 104.2778 if full_width else 0.7082
            ratios = sorted(abs(chan_res[i]) / err[i] for i in range(m))
            med = 0.5 * (ratios[18] + ratios[19])
            assert abs(chan_res[row] - expected_example) < 0.02
            assert abs(med - expected_median) < 0.001
            assert sum(1 for i in range(m) if abs(chan_res[i]) <= err[i]) == (0 if full_width else 26)
            if full_width:
                assert round(100 * chan_res[row] / (1000 * sky[row]), 2) == 0.71
            assert round(100 * err[row] / (1000 * sky[row]), 4) == 0.0047

    all_idx = list(range(43))
    unused_idx = [i for i in range(43) if i not in {4, 10, 13, 16, 19}]
    verify_std(all_idx, False, 49.77284)
    verify_std(all_idx, True, 416717.02527)
    verify_std(unused_idx, False, 43.93173)
    verify_std(unused_idx, True, 371205.40372)


if __name__ == "__main__":
    try:
        import numpy as np
        from scipy.constants import c, h, k
        from scipy.integrate import quad, quad_vec
        from scipy.linalg import eigh
        from scipy.optimize import least_squares
        from fit_mixtures import DATA, CORRELATION
        from forward_inversion import PARAMETERS

        def density(temperature):
            t = (temperature - 1) / 5
            return 0.982 * sum(a * np.exp(-b * t * t) * np.sinh(d * d * t) for a, b, d in PARAMETERS) / 4

        def verify(mask, full_width, expected):
            wave, _, residual, error, galaxy = np.loadtxt(DATA).T
            indices = np.flatnonzero(mask)
            lags = np.abs(indices[:, None] - indices)
            covariance = np.asarray(CORRELATION)[lags] * np.outer(error[mask], error[mask])
            eigenvalues, vectors = eigh(covariance)
            whitener = vectors.T / np.sqrt(eigenvalues[:, None])
            freq = wave[mask] * 100 * c
            amplitude = 2 * h * freq ** 3 / c ** 2 * 1e23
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
            if len(indices) == 38:
                channel_residual = -np.linalg.solve(whitener, result.fun)
                errors = error[mask]
                row = np.flatnonzero(wave[mask] == 5.45).item()
                expected_example = 2732.367 if full_width else -6.944
                expected_median = 104.2778 if full_width else 0.7082
                assert abs(channel_residual[row] - expected_example) < 0.02
                assert abs(np.median(abs(channel_residual) / errors) - expected_median) < .001
                assert sum(abs(channel_residual) <= errors) == (0 if full_width else 26)
                sky_mjy = np.loadtxt(DATA)[mask, 1][row]
                if full_width:
                    assert round(100 * channel_residual[row] / (1000 * sky_mjy), 2) == 0.71
                assert round(100 * errors[row] / (1000 * sky_mjy), 4) == 0.0047

        all_channels = np.ones(43, dtype=bool)
        unused = all_channels.copy()
        unused[[4, 10, 13, 16, 19]] = False
        verify(all_channels, False, 49.77284)
        verify(all_channels, True, 416717.02527)
        verify(unused, False, 43.93173)
        verify(unused, True, 371205.40372)
    except ImportError:
        _run_stdlib()
