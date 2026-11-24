import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from smtornado.tools.converter import FitsConverter


class FitsConversionTests(unittest.TestCase):
    def test_joint_quantiles_match_original_png_and_csv(self):
        rng = np.random.default_rng(17)
        header = fits.Header(
            dict(CRPIX1=700.25, CRPIX2=650.875, R_SUN=211.37, MISSVALS=0, DATAMEAN=250)
        )
        frames = (
            rng.integers(-400, 1200, (1400, 1400), dtype=np.int16),
            rng.standard_normal((1400, 1400), dtype=np.float32),
            np.full((1400, 1400), 250, dtype=np.int16),
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fixture = root / "fits"
            fixture.mkdir()
            for i, frame in enumerate(frames):
                header["DATE-OBS"] = f"2025-01-01T00:{6*i:02d}:10.00"
                fits.HDUList(
                    [fits.PrimaryHDU(), fits.ImageHDU(frame, header=header)]
                ).writeto(fixture / f"aia.lev1.2025-01-01T00{6*i:02d}10Z.171.fits")

            def convert(directory):
                out = root / directory
                FitsConverter(out, out / "index.csv", path_to_fits=fixture).convert()
                return {f.name: f.read_bytes() for f in out.iterdir()}

            original = np.quantile

            def separate_quantiles(image, quantiles):
                if np.isscalar(quantiles):
                    return original(image, quantiles)
                self.assertEqual(quantiles, [0.01, 0.9965])
                return tuple(original(image, q) for q in quantiles)

            with patch(
                "smtornado.tools.converter.np.quantile", side_effect=separate_quantiles
            ):
                baseline = convert("baseline")

            opened = []
            open_fits = fits.open

            def track_open(*args, **kwargs):
                hdus = open_fits(*args, **kwargs)
                opened.append(hdus._file)
                return hdus

            with patch("smtornado.tools.converter.fits.open", side_effect=track_open):
                actual = convert("actual")
            self.assertEqual(len(opened), 6)  # Header and image read per FITS.
            self.assertTrue(all(file.closed for file in opened))
            self.assertEqual(len(actual), 4)  # Three PNGs and one CSV.
            self.assertEqual(actual, baseline)


if __name__ == "__main__":
    unittest.main()
