# Testing physical mixtures in the COBE/FIRAS spectrum

Version 1.1 tests the sky brightness predicted by the temperature distribution of Konar, Bose and Paul. The authors inferred a standard deviation of 0.195 K from five distinct wavelengths. At 1.835 mm, outside those inputs, the fitted mixture is 0.71% too faint. The quoted uncertainty at this wavelength is 0.0047%. The argument concerns a physical mixture of blackbody intensities. Uncertainty about the temperature of a single emitter has a different statistical meaning. [Manuscript](../../output/pdf/firas-inversion.pdf) · [Original study, Eqs. 2, 10 and 14–19 and Tables 2–3](https://doi.org/10.1038/s41598-020-80195-3)

## Reproduction

From the project root, run the following with Python 3, NumPy and SciPy. Matplotlib is needed only to regenerate the figure.

~~~sh
python3 -B research/firas-mixtures/forward_inversion.py
python3 -B research/firas-mixtures/verify_forward.py
python3 -B research/firas-mixtures/fit_mixtures.py
python3 -B research/firas-mixtures/forward_inversion.py --plot research/firas-mixtures/inversion-residuals.pdf
~~~

The manuscript source is in `paper/firas-inversion.tex`. With Tectonic and its TeX bundle available, compile from `paper/` using `tectonic -o ../output/pdf firas-inversion.tex`. The NASA input is `firas_monopole_spec_v1.txt`, SHA-256 `df793c3dca09ebfa7dbc5aa0ec1951daa8884431bc30eff28a710d7516cf50fa`. Column 1 gives wavenumber in cm⁻¹. Columns 3–5 give the sky-averaged residual about a 2.725 K Planck curve, its error, and a Galactic spectral template in kJy/sr. Column 2 uses MJy/sr and is displayed at limited precision. The fit uses the residual column. We transcribed the 43 lag correlations from Fixsen et al. §3.3. The covariance is the correlation at the channel separation times the two published errors. We evaluate the spectrum at the released channel centers. [NASA data and definitions](https://lambda.gsfc.nasa.gov/product/cobe/firas_monopole_spect.html) · [Fixsen et al., §§3.3 and 6](https://arxiv.org/html/astro-ph/9605054)

## Published temperature distribution

Figure 1 and the comparison on page 2 use the same 38 channels after removing the five input wavelengths. The FIRAS channel at 5.45 cm⁻¹ (163.39 GHz or 1.835 mm) is close to the peak of the sky-averaged brightness per unit frequency and also appears in Table 3 of the original paper. Its measured brightness is 383.478 MJy/sr. Its tabulated marginal error is 18 kJy/sr, or 0.018 MJy/sr. The fitted single blackbody and mixture have data-minus-prediction residuals of −6.94 and +2732.37 kJy/sr. For the mixture, 2.73237 / 383.478 × 100 = 0.7125%. The corresponding error fraction is 0.018 / 383.478 × 100 = 0.004694%. Over all 38 channels the median of the absolute residual divided by its own error is 0.708 for the single blackbody and 104.278 for the mixture. The two fits place 26 and zero channels, respectively, within one quoted error. These counts and medians summarize the plotted residuals. The overall χ² incorporates correlations. Refitting with the off-diagonal elements set to zero changes χ² from 43.93 to 41.35 for the single blackbody and from 371,205 to 412,048 for the mixture.

The physical distribution integrates to 0.998709 with the printed coefficients. Exact normalization gives a mean of 2.686022 K and rms of 0.195111 K. Each test refits the mean and a Galactic-template amplitude. The full-width and single-temperature predictions give χ² of 416,717.03 and 49.77 over all channels. Excluding the five distinct wavelength inputs from the original inversion gives 371,205.40 and 43.93. The remaining 38 measurements share an instrument, calibration and some correlated errors with the original five. An independent calculation using a symmetric covariance whitener and a simultaneous fit recovered both comparisons. Adding a free gain, Galactic tilt and amplitude and temperature perturbations to the 9 K dust foreground used in creating the released residuals gives 14,439.39 and 41.02 on the 38 channels. Doubling the quadrature order or recovering a known signal added to the data tests the numerical implementation. [Forward calculation and injection](forward_inversion.py)

The Δχ² threshold of 2.71 is the conventional one-parameter profile rise often used for a one-sided upper bound. We use it as a specified sensitivity threshold. The fits approach a boundary at zero width and omit the full FIRAS instrument-level error analysis. The foreground model, the distribution shape and any additional allowed spectral components must accompany any quoted limit.

For the continuous family obtained by rescaling temperature offsets around a fitted mean, the 43-channel profile reaches this threshold at 0.00959 K rms with one Galactic amplitude and 0.01309 K with the additional tilt. The literal printed normalization with a fitted mean gives χ² = 446,785 at full width. A 0.07804 K test distribution added to the measured residuals is recovered at 0.07802 K. The small-spread estimate for the original distribution is y ≈ (0.1951 / 2.6860)² / 2 = 0.00264. The FIRAS team reported |y| < 0.000015 at 95% confidence. The manuscript uses the exact Planck integral. [Physical mixing calculation](https://doi.org/10.1051/0004-6361/201219590) · [FIRAS measurement](https://doi.org/10.1086/178173)

## Two-temperature sensitivity

A separate calculation mixes blackbodies at temperatures T and (1+d)T with hot-component weight f. Both temperatures refer to the radiation as observed today. We refit T and the Galactic template, restrict the hotter component to the subdominant branch 0 ≤ f ≤ 0.5, and report all intervals passing the same profile threshold.

| Hot-component contrast | Fitted Galactic amplitude | Additional Galactic tilt | Galactic amplitude and free signed Compton y |
|---|---|---|---|
| 10% | 0–0.117% weight | 0–0.237% | 0–3.00% or 40.40–50% |
| 1% | 0–14.45% weight | 0–36.72% | 0–50% |

At low contrast physical mixing has the same leading spectral shape as a temperature shift plus a Compton y distortion. An unrestricted signed template can cancel much of that shape. For a 10% contrast and 50% weight it requires y about −0.00112. This calculation models the freedom to cancel spectral shapes. It supplies no physical mechanism for producing that compensating signal. The weights multiply specific intensities. Converting them into a limit on the proportion of photons produced at late times would require an emission and propagation model. [Mixture code](fit_mixtures.py) · [Physical mixing calculation](https://doi.org/10.1051/0004-6361/201219590)

With no physical mixture imposed, fitting a small temperature shift, the released Galactic template and a linear y term gives y = (−0.227 ± 3.896) × 10⁻⁶ using the tabulated covariance. The FIRAS team's foreground and instrument analysis and a more recent map-based analysis use different information and error treatments. The latter reports (1.2 ± 2.0) × 10⁻⁶. [FIRAS team](https://doi.org/10.1086/178173) · [Fabbian et al.](https://arxiv.org/abs/2512.03038)
