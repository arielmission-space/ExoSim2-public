"""create_psf with one wavelength given as a scalar returns the same image as
with a one-element array, not its transpose."""

import astropy.units as u
import numpy as np

from exosim.utils.psf import airy_rectangle_energy, create_psf


def test_scalar_wavelength_gives_the_same_image():
    fnum = (10, 30)
    cube = create_psf([1.0] * u.um, fnum, 1 * u.um, nzero=2)
    image = create_psf(1.0 * u.um, fnum, 1 * u.um, nzero=2)
    assert cube.shape[0] == 1
    assert image.shape == cube.shape[1:]
    np.testing.assert_array_equal(image, cube[0])


def test_airy_energy_of_a_very_large_window():
    # the encircled energy of an Airy pattern misses about 2 / (pi^2 R) beyond
    # a radius of R F wl: at R = 300 that is 6.8e-4. The square of half width
    # 300 contains a little more than that circle.
    missing = 1 - airy_rectangle_energy(300.0, 300.0)
    assert 3e-4 < missing < 2 / (np.pi**2 * 300)
    # the missing energy keeps falling as 1 / R
    missing_far = 1 - airy_rectangle_energy(3e4, 3e4)
    np.testing.assert_allclose(missing_far, missing / 100, rtol=1e-3)


def test_unknown_shape_is_refused():
    import pytest

    with pytest.raises(ValueError, match="'square' not supported"):
        create_psf([1.0] * u.um, 10, 1 * u.um, shape="square")


def test_create_psf_quadrant_matches_full_grid_bit_for_bit():
    """Quadrant-mirrored single-j1 Airy and Gaussian PSFs are bit-identical to full-grid evaluation."""
    from scipy.special import j1

    from exosim.utils.psf import _window_energy_fraction

    delta = 6.0 * u.um
    for shape in ("airy", "gauss"):
        for fnum in (12.0, (10.0, 22.0)):
            for wl in (1.7 * u.um, np.array([0.8, 1.5, 3.0]) * u.um):
                ratio = fnum[1] / fnum[0] if isinstance(fnum, tuple) else 1.0
                f0 = fnum[0] if isinstance(fnum, tuple) else fnum
                nx, ny = 8, 6
                got = create_psf(
                    wl, fnum, delta, shape=shape, array_size=[2 * nx + 1, 2 * ny + 1]
                )
                d_val = delta.to(wl.unit)
                x = (
                    np.linspace(-nx * d_val.item(), nx * d_val.item(), 2 * nx + 1)
                    * d_val.unit
                )
                y = (
                    np.linspace(-ny * d_val.item(), ny * d_val.item(), 2 * ny + 1)
                    * d_val.unit
                )
                yy, xx = np.meshgrid(y, x)
                yy /= ratio
                if shape == "airy":
                    d = 1.0 / (f0 * (1.0e-30 * d_val.unit + wl))
                    arg = (
                        1.0e-20 * d_val.unit
                        + np.pi * np.multiply.outer(np.sqrt(yy * yy + xx * xx), d)
                    ).value
                    img = (j1(arg) / arg) * (j1(arg) / arg)
                else:
                    sigma = (
                        1.029
                        * f0
                        * (1.0e-30 * d_val.unit + wl)
                        / np.sqrt(8.0 * np.log(2.0))
                    )
                    d = 0.5 / (sigma * sigma)
                    img = np.exp(-np.multiply.outer(yy * yy + xx * xx, d).value)
                valid = np.asarray(wl.value > 0.0)
                f_in = _window_energy_fraction(
                    shape, f0, ratio, wl, d_val, img.shape[0], img.shape[1], valid
                )
                img /= np.where(valid, img.sum(axis=(0, 1)), 1.0)
                img *= np.where(valid, f_in, 1.0)
                expected = img if img.ndim == 2 else np.moveaxis(img, -1, 0)
                np.testing.assert_array_equal(got, expected)
