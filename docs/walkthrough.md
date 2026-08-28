# A guided tour of `tng-hsc-mocks`

This document explains, in plain language, how the code in this repository
works. It assumes you are **new to programming**: every concept is explained
the first time it appears.

## Before you start: Python concepts you will meet

**Modules and imports.** Every `.py` file is a *module*. Code from other files
is pulled in at the top of the file:

```python
import numpy as np              # whole numpy library, nicknamed "np"
from data import load_catalog   # one function from our own data.py
```

**Functions.** Reusable recipes. They take inputs (*arguments*) and hand back
a result:

```python
def normalise(image):
    """Squeeze pixel values into the range 0..1."""
    low, high = image.min(), image.max()
    return (image - low) / (high - low)
```

The triple-quoted string is a *docstring* - a note saying what the function
does. Every function in these projects has one; when opening an unfamiliar
file, read the docstrings first and you already understand 80% of it.

**Classes.** A way to bundle data together with the functions that operate on
it. Two examples you will meet:

- `ClassMap` (building-segmentation): stores class names and their colours,
  and knows how to translate between "colour picture" and "number picture".
- `MergerCNN` (galaxy-merger-classification): a neural network. Its two special
  functions are `__init__` ("build me") and `forward` ("run this input through").

**Command-line options (`argparse`).** Scripts accept settings without editing
code:

```bash
python train.py --epochs 50 --representation raw
```

Look for `parser.add_argument(...)` lines near the bottom of each script -
that is just a menu of options with sensible defaults.

**`if __name__ == "__main__":`.** Found at the bottom of most files. It means
"run this only when the file itself is executed" - so the same file works both
as a library others import from, and as a program you can run directly.

### The libraries used everywhere

| library | what it is |
|---|---|
| **NumPy** (`numpy`) | fast arrays of numbers. An **image is a NumPy array**: a grid of pixel values. `image[10:20, 30:40]` grabs a rectangle of pixels. |
| **pandas** (`pandas`) | tables with named columns, like a programmable spreadsheet. Galaxy catalogues live in these ("DataFrames"). |
| **PyTorch** (`torch`) | builds and trains neural networks. Wraps arrays in *tensors* that GPUs can process. |
| **matplotlib** | draws figures. **astropy** reads astronomy files. **PIL** reads normal images. **scikit-learn** provides ready-made quality metrics. |

### Words from machine learning

- **model / network** - a mathematical function with millions of adjustable
  numbers (*weights*). Adjusting those weights is *training*.
- **training loop** - show examples → measure how wrong the guesses are
  (the *loss*) → nudge weights to be less wrong → repeat thousands of times.
- **epoch** - one full pass through all training images.
- **batch** - images processed together in one go (e.g. 256).
- **train/validation/test split** - three disjoint piles: learn from the first,
  tune choices on the second, touch the third only once for the honest final
  score. Keeping data aside prevents *overfitting* (memorising instead of
  learning).


## How the code works

*Files: `cosmo.py`, `make_mocks.py`, `validate.py`*

### The problem

We want many labelled galaxy photos to train on, but real telescopes give few.
Huge computer simulations (IllustrisTNG) instead track every star of every
simulated galaxy as a *particle*. This project turns those star lists into
images that look like they were taken by a real survey camera (Subaru's Hyper
Suprime-Cam, HSC), in four steps that mirror how a real camera works:

```
star particles -> noiseless picture -> blur (atmosphere) -> photon noise -> paste onto real sky
  (cosmo.py)      (render_counts)       (gaussian_psf)      (inject)        (inject)
```

Pasting into a **real** photo is the trick: the fake image inherits the real
sky background and neighbouring galaxies, so anything trained on the fakes is
already used to reality.

### cosmo.py - converting simulation units

The simulation measures positions in odd units (*ckpc/h*) and its box repeats
like wallpaper. Two helpers fix this:

```python
def unwrap_periodic(coords, centre, box_size=75000.0):
    rel = np.asarray(coords, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    return rel - box_size * np.round(rel / box_size)
```

Each particle is shifted to the copy nearest the galaxy centre - without it,
half a galaxy could render on the wrong edge of the image.

```python
def kpc_per_arcsec(redshift):
    return float(COSMOLOGY.kpc_proper_per_arcmin(redshift).value / 60.0)
```

How much physical space one pixel covers depends on distance. Distance is
measured by *redshift* - light stretched toward red by the expansion of the
universe; bigger redshift = farther away. Astropy's built-in cosmology does
the heavy maths. Because far things look smaller, `REDSHIFT_BINS` assigns each
redshift range an image size (320px nearby ... 128px far).

### make_mocks.py - the pipeline

**Mass → light.** A star's brightness depends on its age and metal content.
The FSPS package computes this; `build_grid` runs it once over a grid of
ages x metallicities x redshifts and caches the answer in `sps_grid.npz`
(then `load_grid` can interpolate any point instantly). The physics lives in
`ab_magnitude`; conceptually it is just *"add up the star's spectrum weighted
by the telescope filter"*.

**Particles → image** (`render_counts`). The core loop:

```python
counts = np.zeros((npix, npix))                       # black canvas
inside = (x_pix >= 0) & (x_pix < npix) & ...
mag = mag_per_msun - 2.5 * np.log10(mass_msun)        # brightness of each particle
particle_counts = 10.0 ** (0.4 * (zeropoint - mag))
np.add.at(counts, (y_pix[inside].astype(int), x_pix[inside].astype(int)),
          particle_counts)                            # drop light on the canvas
```

Astronomers measure brightness in *magnitudes*, where brighter = smaller
number - hence the two power-of-10 conversions. `np.add.at` sums all particles
landing on the same pixel.

**Blur.** The atmosphere smears point lights; that smearing pattern is the
*PSF*. One line applies it: `convolve_fft(light, gaussian_psf())`.

**Noise + injection** (`inject`):

```python
gain = gain_from_sky(zeropoint, sky_rms)
electrons = np.maximum(galaxy_counts, 0.0) * gain
noisy = rng.poisson(electrons) / gain     # photons arrive randomly!
return field_cutout + noisy               # add galaxy to a real sky square
```

Cameras count photons, which arrive randomly (*Poisson statistics*) - that is
what `rng.poisson` simulates. Finally we cut a random square from a real HSC
photo and simply add our noisy galaxy on top, saving the result as a FITS file
(the standard astronomy format) with a header recording how it was made.

### validate.py - did we fool anyone?

If mocks looked obviously fake, models would learn the wrong lessons. So empty
mock backgrounds are compared against empty real patches: median sky level,
roughness (`clipped_stats` discards outlier pixels first), and whether
neighbouring pixel noises are correlated (`autocorrelation_lag1` - random
photon noise isn't correlated, real detector noise is). The **KS test**
(`ks_2samp`) asks "could these two piles of numbers come from the same
source?" - p close to 1 means indistinguishable. In the actual study nothing
separated the mocks from real sky.

