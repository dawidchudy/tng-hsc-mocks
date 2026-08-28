# tng-hsc-mocks

Mock HSC galaxy images built from IllustrisTNG simulations, following
Margalef-Bentabol et al. (2024), *Galaxy merger challenge*, §3.2:

1. render the simulated galaxy in survey counts - each star particle gets a light
   contribution from an FSPS stellar-population grid (age, metallicity, redshift)
2. convolve with a PSF
3. add the galaxy's own Poisson shot noise
4. inject it into a **real** HSC cutout

The injection step is the one that matters: it gives the mock the survey's real
sky, correlated noise and neighbouring sources, which is exactly what a CNN
trained on mocks will meet in actual data.

![Pipeline stages](figures/pipeline-steps.png)

## Validation

120 mocks vs 300 real sky cutouts from the same field, same size, same selection:

| statistic | mock | real HSC | KS p |
|---|---|---|---|
| background level | 0.00338 | 0.00321 | 0.95 |
| background RMS | 0.03331 | 0.03304 | 0.59 |
| noise ACF lag 1 | 0.269 | 0.291 | 0.32 |

![Mock and real distributions, background through morphology](figures/background-validation.png)

Nothing separates them on the sky. Against magnitude-matched real galaxies the
morphology does differ - mocks come out more concentrated and less asymmetric,
which is what dust-free light maps at finite particle resolution should do.

![Morphology of mocks against real galaxies](figures/morphology-validation.png)

![Mock and real galaxies](figures/mock-vs-real-galaxies.png)

## Data

Every input is public, and none of it is redistributed here - download it
yourself into `data/`, which is gitignored.

- Particle cutouts: [IllustrisTNG](https://www.tng-project.org/data/) public data
  release, via its API. Registration is free and gives you a personal API key -
  keep it in the `TNG_API_KEY` environment variable, never in a file. Cutouts go
  under `data/tng_cutouts/`.
- Survey image: an i-band coadd patch from the
  [HSC-SSP](https://hsc-release.mtk.nao.ac.jp/) public data release (PDR3 here),
  fetched with the DAS cutout tool. Registration is free. Saved as
  `data/hsc_patch.fits`.
- Filter curve for the band the SPS grid is built against, `data/HSC_i.dat`,
  from the same site.

## Usage

```bash
pip install -r requirements.txt

python make_mocks.py --field data/hsc_patch.fits --limit 20   # builds sps_grid.npz on first run
# the grid records its filter; a different --filter-curve needs its own --grid
python validate.py --real-cutouts data/real_cutouts/
```

`notebooks/make_mocks_walkthrough.ipynb` shows one galaxy at every pipeline stage.

## Files

| file | what it does |
|---|---|
| `cosmo.py` | Planck15 helpers: kpc/arcsec, stellar ages, redshift-bin image sizes |
| `make_mocks.py` | SPS grid + the four pipeline steps + FITS output |
| `validate.py` | background statistics and KS tests, mock vs real |

The gain that sets the shot noise comes from the measured sky, so the sky is
measured with sigma clipping (`clipped_stats`) and `validate.py` reuses the same
function - a disagreement between them is then about the images, never about how
the sky was measured.

## A guided tour of the code

[`docs/walkthrough.md`](docs/walkthrough.md) explains the whole repository line by
line, assuming no prior programming experience.
