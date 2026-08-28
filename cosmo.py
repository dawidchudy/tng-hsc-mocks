"""Cosmology helpers for turning simulation units into observed ones."""

import numpy as np
from astropy.cosmology import Planck15

COSMOLOGY = Planck15

#: Redshift bins and the cutout size (pixels) each is stored at.
REDSHIFT_BINS = ((0.1, 0.31, 320), (0.31, 0.52, 192), (0.52, 0.76, 160), (0.76, 1.0, 128))


def kpc_per_arcsec(redshift):
    """Proper kpc subtended by one arcsecond at this redshift."""
    return float(COSMOLOGY.kpc_proper_per_arcmin(redshift).value / 60.0)


def stellar_ages_gyr(formation_scale_factor, redshift):
    """Ages in Gyr of star particles formed at the given scale factors."""
    a = np.asarray(formation_scale_factor, dtype=np.float64)
    ages = np.full(a.shape, 0.001)
    good = a > 0
    if np.any(good):
        z_form = 1.0 / a[good] - 1.0
        ages[good] = COSMOLOGY.age(redshift).value - COSMOLOGY.age(z_form).value
    return np.clip(ages, 1e-3, None)


def npix_for_redshift(redshift):
    """Cutout side length for the redshift bin containing this galaxy."""
    for zmin, zmax, npix in REDSHIFT_BINS:
        if zmin <= redshift < zmax:
            return npix
    raise ValueError(f"redshift {redshift} outside the sample")


def unwrap_periodic(coords, centre, box_size=75000.0):
    """Shift coordinates into the periodic image nearest to the centre."""
    rel = np.asarray(coords, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    return rel - box_size * np.round(rel / box_size)
