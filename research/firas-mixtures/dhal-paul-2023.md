# Checks of Dhal & Paul (2023)

[Investigation on CMB monopole and dipole using blackbody radiation inversion](https://doi.org/10.1038/s41598-023-30414-4), Sci. Rep. 13, 3316 (2023), cited 22 times. It is a follow-up to Konar, Bose & Paul (2021) in the same journal, with the same corresponding author. It replaces the 2021 sinh ansatz with a Gaussian (Eqs. 7 and 10).

It reports a monopole of 2.741 ± 0.018 K and a dipole of 2.748 ± 0.270 K. It reads the spreads as physical mixtures of blackbodies, and reports y = 2.157×10⁻⁵ and μ = 1.208×10⁻⁴ for the monopole and about 10⁻² for the dipole.

Reproduce with:

~~~sh
python3 -W ignore -B research/firas-mixtures/bri2023_check.py
~~~

## Monopole: the conclusions do not hold

- **Inputs are FIRAS data.** The Table 2 "original" intensities equal column 2 of the released FIRAS spectrum. Each triplet uses three adjacent FIRAS channels (Table 1).
- **The reported χ² is wrong.** The paper gives a reduced χ² of 1.55 for its Table 2 reconstruction. With the quoted FIRAS errors, the 10 tabulated points give χ² = 56,105. The reconstruction misses by up to 147 errors. This uses only the paper's own numbers and the FIRAS errors.
- **The tabulated reconstruction is a single-temperature curve.** To every printed digit, the Table 2 reconstruction equals 0.9843 × B(2.7408 K), computed with h = 6.626×10⁻³⁴, k = 1.38×10⁻²³ and c = 3×10⁸ at the printed frequencies. The factor 0.9843 is the area of the distribution before normalization. An integral over the distribution reproduces the printed digits in only 4 of the 10 rows. A curve of this form cannot test the spread.
- **The y and μ values exceed the limits the paper calls them consistent with.** It reports y = 2.157×10⁻⁵ and μ = 1.208×10⁻⁴ as "consistent with" |y| < 1.5×10⁻⁵ and |μ| < 9×10⁻⁵. Both exceed those limits. Its y is 5.6 standard errors from our fit to all 43 channels, y = (−0.2 ± 3.9)×10⁻⁶.
- **The published distribution is far off the data.** Rebuilt from Table 1 and normalized as in their Eq. (12), it has mean 2.7408 K and standard deviation 0.0195 K. Their Eq. (15) gives 3.493×10⁻⁴ K², or 0.0187 K; we get 3.808×10⁻⁴ K² from their Table 1. As published, it gives χ² = 2.8 million on the 43 FIRAS channels with CODATA constants, and 1.8 million with the rounded constants. Its mean is 13–16 mK too high.
- **Refitting the mean leaves the spread disfavoured, but not overwhelmingly.** With the mean refitted and the Galactic amplitude free, χ² = 93.9 against 49.77 for one blackbody, a difference of 6.6 standard errors. If the Galactic spectrum may also tilt, χ² = 63.7 against 49.8, or 3.7 standard errors. This comparison does not depend on the constants. The stronger objections are the ones above and below: the paper's own numbers contradict its claims, and its method cannot measure a spread this small.
- **The published solutions do not solve the published equations.** How large the miss is depends on the physical constants assumed. The printed frequencies imply c = 3×10⁸ m/s. With CODATA constants the four triplets miss their FIRAS inputs by up to 0.61%, 1.50%, 0.32% and 0.14%. With h = 6.626×10⁻³⁴, k = 1.38×10⁻²³ and c = 3×10⁸ they miss by up to 0.17%, 1.12%, 0.18% and 0.39%. The second triplet misses by about 1% either way, 181–315 quoted errors. With the amplitude m refitted, shape mismatches of 0.05–0.13% remain, 2.5 to 25 times the largest quoted error in each triplet.
- **Exact solutions of the same triplets give no 0.018 K width.** Two triplets have no real width (negative variance). The other two give 0.181 K and 0.094 K. A perfect 2.725 K blackbody gives zero width in all four.
- **Adjacent channels cannot resolve the width.** Their error-amplification coefficients |cᵢ| are 128–386 K². The quoted FIRAS errors therefore scatter the variance by 0.014–0.047 K², a width noise floor of 0.12–0.22 K.
- **The introduction misstates the literature.** It says that "the radiation observed was caused by the mixing of black bodies with different temperatures rather than a single blackbody". No observation shows this.

## Dipole: not settled by the dipole data alone

The measured dipole and its error bars are Table 3 of Fixsen et al. (1996), saved here as `fixsen1996_dipole_table3.txt`. The paper's Table 4 "original" values are those measurements.

- **The published distribution fits the measured dipole worse than one temperature.** With the amplitude free and diagonal errors over 43 channels, χ² = 366 for the published distribution (mean 2.722 K, spread 0.270 K). A single temperature gives 118 at 2.725 K, and 111 with the temperature fitted (2.717 K).
- **A constant offset fits the dipole table better than a spread does.** A single temperature plus a constant offset of 30 ± 4 kJy/sr gives χ² = 51.7. With the offset included, the fitted variance is −0.001 ± 0.021 K², consistent with zero. The five lowest channels carry most of the excess.
- **Without an offset, the dipole table does not exclude a broadened shape.** If the distribution's mean is also refitted, χ² falls to 61.9 at a mean of 2.667 K. A linear fit with amplitude, temperature and variance free gives a variance of +0.055 ± 0.008 K². With the temperature fixed at 2.725 K it gives +0.0046 ± 0.0040 K², consistent with zero.
- **The quoted dipole errors do not describe the scatter.** Even the best single-temperature fit has χ² = 111 for 41 degrees of freedom. The lowest five channels sit 2–5 errors above the FIRAS team's fit. The FIRAS paper notes that the fitted dipole depends on the Galactic cut and the Galaxy model. A formal preference for a broadened shape may therefore reflect unmodelled systematics.
- **The paper's Table 4 reconstruction is not what its distribution predicts.** The Table 3 distribution predicts up to 32% more than the tabulated reconstruction (0.90 against 0.68 at 640 GHz). The tabulated reconstruction equals 1.0043 × T_amp dB/dT at 2.7221 K, a single temperature, to within 0.003 table units. With the channel correlations of Fixsen et al. §3.3, the four χ² values above become 105.1, 97.0, 286.7 and 58.6.
- **A physical argument, not a data test.** The kinematic dipole of a monopole spectrum I is proportional to 3I − ν dI/dν. The monopole is a blackbody to within a spread of 0.0096 K, so a 0.27 K spread in the dipole cannot be a property of the CMB.
- **It compares two different things.** The paper says the 0.27 K spread "exceeds" the 3.3 mK expected from our motion. But 3.3 mK is the dipole's amplitude, not a width of any temperature distribution.
