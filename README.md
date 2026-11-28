# Reported temperature spreads in the cosmic microwave background are not in the COBE/FIRAS data

**Tom Maciejewski** · Preprint v1.1 · 28 November 2026

[Read the paper (PDF)](output/pdf/firas-inversion.pdf)

Archived on Zenodo: [10.5281/zenodo.24637048](https://doi.org/10.5281/zenodo.24637048) (version 1.1.0). All versions: [10.5281/zenodo.24637047](https://doi.org/10.5281/zenodo.24637047).

Konar, Bose and Paul (2021) inverted COBE/FIRAS intensities at five wavelengths. They reported a 0.195 K spread in the temperature of the cosmic microwave background, which they read as a mixture of blackbodies. Dhal and Paul (2023) repeated the method and reported 0.018 K. This paper tests both.

1. **The data exclude the 2021 mixture.** At the 38 FIRAS wavelengths not used in the inversion, the mixture predicts 0.71% too little radiation near the spectral peak, where the quoted error is 0.0047%. Its χ² is 371,205, against 43.93 for a single 2.725 K blackbody.
2. **The 2021 inversion does not produce the width.** The published solutions predict 0.8–2.1% less than the paper's own input intensities. Solved exactly, the same equations give zero width for an exact blackbody. From the printed inputs or from the FIRAS data they give either no real solution or widths that differ from triplet to triplet.
3. **The 2023 follow-up fails the same tests.** Its y and μ exceed the limits it cites. Its tabulated reconstruction misses the data by up to 147 errors. Its equations do not give 0.018 K, and its triplets cannot resolve spreads below about 0.1 K.
4. **FIRAS allows only a small physical spread.** A narrow spread of temperatures must be below 0.010–0.015 K at 95% confidence, depending on how foregrounds and systematic errors are treated.

[Manuscript source](paper/firas-inversion.tex) · [Archived data, scripts and reproduction instructions](research/firas-mixtures/README.md) · [2021 study](https://doi.org/10.1038/s41598-020-80195-3) · [2023 study](https://doi.org/10.1038/s41598-023-30414-4) · [NASA FIRAS release](https://lambda.gsfc.nasa.gov/product/cobe/firas_monopole_spect.html)
