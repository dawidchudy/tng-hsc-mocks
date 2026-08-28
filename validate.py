"""Compare mock images against real HSC cutouts: does anything give the mocks away?"""

import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.stats import ks_2samp

# The same estimator the pipeline uses to set the gain, so a disagreement here
# is a disagreement about the images, never about how the sky was measured.
from make_mocks import clipped_stats


def autocorrelation_lag1(image):
    """Correlation of neighbouring pixels - real noise is correlated, Poisson is not."""
    image = image - np.median(image)
    a, b = image[:, :-1].ravel(), image[:, 1:].ravel()
    return float(np.corrcoef(a, b)[0, 1])


def background_of(path, border=10):
    """Background stats of an image, using only its outer frame."""
    with fits.open(path) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float64)
    top_bottom = np.concatenate([data[:border], data[-border:]], axis=0)
    left_right = np.concatenate([data[:, :border], data[:, -border:]], axis=1)
    median, rms = clipped_stats(np.concatenate([top_bottom.ravel(), left_right.ravel()]))
    return median, rms, autocorrelation_lag1(top_bottom)


def compare(mock_values, real_values):
    """Mean of each sample plus the KS p-value that they share a distribution."""
    return {
        "mock": round(float(np.mean(mock_values)), 5),
        "real": round(float(np.mean(real_values)), 5),
        "ks_p": round(float(ks_2samp(mock_values, real_values).pvalue), 3),
    }


def main():
    """Compare every mock background against every real one and print the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mocks", type=Path, default=Path("mocks"))
    parser.add_argument("--real-cutouts", type=Path, required=True,
                        help="directory of real HSC cutouts to compare against")
    parser.add_argument("--out", type=Path, default=Path("validation.json"))
    args = parser.parse_args()

    mock_stats = [background_of(p) for p in sorted(args.mocks.glob("*.fits"))]
    real_stats = [background_of(p) for p in sorted(args.real_cutouts.glob("*.fits"))]
    if not mock_stats or not real_stats:
        raise SystemExit("need at least one mock and one real cutout")

    mock_columns, real_columns = list(zip(*mock_stats)), list(zip(*real_stats))
    report = {"n_mock": len(mock_stats), "n_real": len(real_stats)}
    for name, index in (("background_level", 0), ("background_rms", 1), ("noise_acf_lag1", 2)):
        report[name] = compare(mock_columns[index], real_columns[index])

    print(json.dumps(report, indent=2))
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
