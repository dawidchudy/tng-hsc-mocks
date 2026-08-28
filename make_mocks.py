"""Build mock HSC galaxy images from IllustrisTNG particle data.

Pipeline, following Margalef-Bentabol et al. (2024) §3.2:
 1. render the star particles in survey counts (FSPS mass-to-light grid)
 2. convolve with a PSF
 3. add the galaxy's own Poisson shot noise
 4. inject it into a real HSC cutout
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.convolution import convolve_fft
from astropy.io import fits

from cosmo import COSMOLOGY, kpc_per_arcsec, npix_for_redshift, stellar_ages_gyr, unwrap_periodic

PIXEL_SCALE = 0.168      # arcsec / pixel (HSC)
ZEROPOINT_DEFAULT = 27.0
SKY_BRIGHTNESS = 20.40   # mag/arcsec^2 of the HSC i band sky


# ---------------------------------------------------------------- SPS grid


def read_filter_curve(path):
    """Two columns, wavelength and throughput, sorted by wavelength."""
    data = np.loadtxt(path)
    order = np.argsort(data[:, 0])
    return data[order, 0], data[order, 1]


def ab_magnitude(wave_rest, l_lambda_lsun_aa, filter_wave, filter_thru, redshift):
    """Apparent AB magnitude of one solar mass of surviving stars at redshift."""
    trapz = getattr(np, "trapezoid", None) or np.trapz
    wave_obs = wave_rest * (1.0 + redshift)
    d_l_cm = float(COSMOLOGY.luminosity_distance(redshift).to("pc").value) * 3.0857e18
    f_lambda = l_lambda_lsun_aa * 3.828e33 / (4.0 * np.pi * d_l_cm**2 * (1.0 + redshift))

    thru = np.interp(wave_obs, filter_wave, filter_thru, left=0.0, right=0.0)
    f_nu = trapz(f_lambda * thru * wave_obs, wave_obs) / (
        2.99792458e18 * trapz(thru / wave_obs, wave_obs)
    )
    return float(-2.5 * np.log10(f_nu / 3631e-23))


def build_grid(filter_curve, redshifts, out_path="sps_grid.npz"):
    """Magnitude per surviving solar mass over age x metallicity x redshift (FSPS).

    The filter the grid was integrated against is written into the file: a grid
    built for HSC-i is meaningless for any other band, and the cache would
    otherwise be reused silently after `--filter-curve` changes.
    """
    import fsps

    filt_wave, filt_thru = read_filter_curve(filter_curve)
    log_zsol = np.linspace(-2.0, 0.5, 15)
    pop = fsps.StellarPopulation(zcontinuous=1, imf_type=1, sfh=0)

    mags = None
    for ilz, lz in enumerate(log_zsol):
        pop.params["logzsol"] = float(lz)
        wave, spec = pop.get_spectrum(peraa=True)
        ages = np.asarray(pop.log_age)
        surviving = np.asarray(pop.stellar_mass, dtype=np.float64)
        if mags is None:
            mags = np.empty((ages.size, log_zsol.size, len(redshifts)))
        for ia in range(ages.size):
            per_msun = spec[ia] / max(float(surviving[ia]), 1e-8)
            for ired, z in enumerate(redshifts):
                mags[ia, ilz, ired] = ab_magnitude(wave, per_msun, filt_wave, filt_thru, z)
    np.savez_compressed(out_path, log_age_yr=ages, log_zsol=log_zsol,
                        redshift=np.asarray(redshifts), mag=mags,
                        filter_name=np.asarray(Path(filter_curve).stem))
    print(f"built {out_path} for filter {Path(filter_curve).stem}")


def load_grid(path="sps_grid.npz", filter_curve=None):
    """Interpolator over the cached grid, refusing a grid built for another band."""
    from scipy.interpolate import RegularGridInterpolator

    with np.load(path) as data:
        grid = {key: data[key] for key in ("log_age_yr", "log_zsol", "redshift", "mag")}
        cached_filter = str(data["filter_name"]) if "filter_name" in data else None
    wanted = Path(filter_curve).stem if filter_curve is not None else None
    if wanted is not None and cached_filter != wanted:
        built_for = f"filter {cached_filter!r}" if cached_filter else "an unrecorded filter"
        raise SystemExit(
            f"{path} was built for {built_for}, not {wanted!r}. Delete it, or pass "
            f"--grid with a path of its own, so this band gets a grid of its own."
        )
    interpolator = RegularGridInterpolator(
        tuple(grid[name] for name in ("log_age_yr", "log_zsol", "redshift")),
        grid["mag"], bounds_error=False, fill_value=None,
    )

    def apparent_mag(log_age_yr, log_zsol, redshift):
        """Magnitude per surviving solar mass, interpolated and clipped to the grid."""
        points = np.column_stack([
            np.clip(log_age_yr, grid["log_age_yr"][0], grid["log_age_yr"][-1]),
            np.clip(log_zsol, grid["log_zsol"][0], grid["log_zsol"][-1]),
            np.full_like(np.asarray(log_age_yr), float(redshift)),
        ])
        return interpolator(points)

    return apparent_mag


# ------------------------------------------------------------ mock builder


def render_counts(particles, apparent_mag, zeropoint, redshift):
    """Star particles -> noiseless count image at this galaxy's cutout size."""
    coords, masses, a_form, metals = particles
    npix = npix_for_redshift(redshift)

    # The median is only a sensible centre once the box wrap is undone, and the
    # wrap can only be undone about a centre: seed it on one particle, then
    # re-centre on the median of the unwrapped cloud.
    centre = coords[0]
    for _ in range(2):
        centre = centre + np.median(unwrap_periodic(coords, centre), axis=0)
    rel_kpc = unwrap_periodic(coords, centre) * ((1 / (1 + redshift)) / 0.6774)
    scale = kpc_per_arcsec(redshift)
    x_pix = rel_kpc[:, 0] / scale / PIXEL_SCALE + npix / 2.0
    y_pix = rel_kpc[:, 1] / scale / PIXEL_SCALE + npix / 2.0

    mass_msun = masses * 1e10 / 0.6774
    log_age = np.log10(stellar_ages_gyr(a_form, redshift) * 1e9)
    log_zsol = np.log10(np.clip(metals / 0.0142, 1e-4, 10.0))

    counts = np.zeros((npix, npix))
    inside = (x_pix >= 0) & (x_pix < npix) & (y_pix >= 0) & (y_pix < npix)
    mag_per_msun = apparent_mag(log_age[inside], log_zsol[inside], redshift)
    mag = mag_per_msun - 2.5 * np.log10(np.maximum(mass_msun[inside], 1e-12))
    particle_counts = 10.0 ** (0.4 * (zeropoint - mag))
    np.add.at(counts, (y_pix[inside].astype(int), x_pix[inside].astype(int)), particle_counts)
    return counts


def gaussian_psf(fwhm_arcsec=0.6):
    """Normalised Gaussian PSF kernel of the given seeing, on the pixel grid."""
    sigma = fwhm_arcsec / 2.3548 / PIXEL_SCALE
    size = int(np.ceil(6 * sigma)) // 2 * 2 + 1
    y, x = np.mgrid[:size, :size] - size // 2
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def clipped_stats(image, sigma=3.0, iterations=5):
    """Sigma-clipped (median, rms) of an image, sources and outliers rejected."""
    values = np.asarray(image, dtype=np.float64).ravel()
    for _ in range(iterations):
        median = np.median(values)
        rms = np.std(values)
        keep = np.abs(values - median) < sigma * rms
        if keep.all():
            break
        values = values[keep]
    return float(np.median(values)), float(np.std(values))


def gain_from_sky(zeropoint, sky_rms):
    """Electrons per count inferred from the measured sky level."""
    sky_counts = 10.0 ** (0.4 * (zeropoint - SKY_BRIGHTNESS)) * PIXEL_SCALE**2
    return sky_counts / sky_rms**2


def inject(galaxy_counts, field_cutout, zeropoint, rng):
    """Add the galaxy plus its own shot noise to a real sky cutout.

    The gain is inferred from the sky noise, so that noise has to be measured
    on the sky rather than on the sources sitting in it: sigma clipping, not a
    cut at three times the median. On a background-subtracted coadd the median
    is near zero, so a `< 3 * median` cut keeps only the lower half of the noise
    distribution and reports about 0.6 sigma - a gain 2.5x too high and shot
    noise 1.6x too small.
    """
    _, sky_rms = clipped_stats(field_cutout)
    gain = gain_from_sky(zeropoint, sky_rms)
    electrons = np.maximum(galaxy_counts, 0.0) * gain
    noisy = rng.poisson(electrons) / gain
    return field_cutout + noisy


def make_mock(cutout_path, field_path, apparent_mag, rng, zeropoint=ZEROPOINT_DEFAULT):
    """One TNG subhalo -> one mock FITS image."""
    import h5py

    with h5py.File(cutout_path) as handle:
        coords = handle["PartType4/Coordinates"][:]
        masses = handle["PartType4/Masses"][:]
        a_form = handle["PartType4/GFM_StellarFormationTime"][:]
        metals = handle["PartType4/GFM_Metallicity"][:]
        redshift = float(handle.attrs.get("redshift", handle["PartType4"].attrs.get("redshift", 0)))

    keep = a_form > 0
    if not keep.any():
        raise ValueError(f"{cutout_path}: no star particles")

    light = render_counts((coords[keep], masses[keep], a_form[keep], metals[keep]),
                          apparent_mag, zeropoint, redshift)
    convolved = convolve_fft(light, gaussian_psf())

    with fits.open(field_path) as hdul:
        field = np.asarray(hdul[0].data, dtype=np.float64)
    npix = light.shape[0]
    y0 = rng.integers(0, field.shape[0] - npix)
    x0 = rng.integers(0, field.shape[1] - npix)
    cutout = field[y0:y0 + npix, x0:x0 + npix]

    image = inject(convolved, cutout, zeropoint, rng)

    header = fits.Header()
    header["REDSHIFT"] = redshift
    header["MAGZERO"] = zeropoint
    header["PIXSCALE"] = PIXEL_SCALE
    header["FIELD"] = Path(field_path).name
    header["INJY"] = int(y0)
    header["INJX"] = int(x0)
    return fits.PrimaryHDU(image.astype(np.float32), header=header)


def main():
    """Turn every TNG cutout on disk into one mock FITS image."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutouts", type=Path, default=Path("data/tng_cutouts"))
    parser.add_argument("--field", type=Path, required=True, help="real HSC patch (FITS)")
    parser.add_argument("--filter-curve", type=Path, default=Path("data/HSC_i.dat"))
    parser.add_argument("--grid", type=Path, default=Path("sps_grid.npz"),
                        help="cached FSPS magnitude grid; one per filter")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("mocks"))
    args = parser.parse_args()

    if not args.grid.exists():
        redshifts = np.linspace(0.1, 1.0, 19)
        build_grid(args.filter_curve, redshifts, args.grid)
    apparent_mag = load_grid(args.grid, args.filter_curve)

    args.out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    cutouts = sorted(args.cutouts.glob("*.hdf5"))
    if args.limit:
        cutouts = cutouts[:args.limit]

    for path in cutouts:
        try:
            hdu = make_mock(path, args.field, apparent_mag, rng)
        except Exception as error:
            print(f"skipped {path.name}: {error}")
            continue
        target = args.out / f"{path.stem}_mock.fits"
        fits.HDUList([hdu]).writeto(target, overwrite=True)
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
