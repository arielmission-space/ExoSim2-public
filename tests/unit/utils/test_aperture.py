"""
Behavioural tests for the aperture-finding utilities.

Each function optimises an aperture on a PSF so that it collects a requested
fraction of the encircled energy. The tests check that the returned aperture
actually collects that fraction, that the reported area is consistent, and that
asking for more energy yields a larger aperture.
"""

import numpy as np
import pytest
from scipy.special import erfinv

from exosim.utils.aperture import (
    _rectangle_energy,
    find_bin_aperture,
    find_elliptical_aperture,
    find_rectangular_aperture,
    psf_centre,
    whole_axis,
)


def _gaussian_psf(shape=(41, 41), sigma=4.0):
    ny, nx = shape
    y, x = np.mgrid[0:ny, 0:nx]
    cy, cx = (ny - 1) / 2, (nx - 1) / 2
    psf = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))
    return psf / psf.sum()


def _elongated_psf(sigma_x, sigma_y, shape=(128, 128)):
    """Gaussian centred on ``shape / 2``, where the apertures are centred."""
    ny, nx = shape
    y, x = np.mgrid[0:ny, 0:nx]
    psf = np.exp(
        -((x - nx / 2) ** 2) / (2 * sigma_x**2) - ((y - ny / 2) ** 2) / (2 * sigma_y**2)
    )
    return psf / psf.sum()


class TestRectangleEnergy:
    """Sums worked out by hand, with pixel i covering i - 0.5 to i + 0.5."""

    image = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

    @pytest.mark.parametrize(
        ("center", "w", "h", "expected"),
        [
            ((1, 1), 1.0, 1.0, 5.0),  # the central pixel
            ((1, 1), 2.0, 1.0, 5.0 + 0.5 * (4.0 + 6.0)),  # half of its x neighbours
            ((1, 1), 1.0, 2.0, 5.0 + 0.5 * (2.0 + 8.0)),  # half of its y neighbours
            ((0.5, 0.5), 1.0, 1.0, 0.25 * (1.0 + 2.0 + 4.0 + 5.0)),  # on a corner
            ((1, 1), 100.0, 100.0, 45.0),  # larger than the image
            ((10, 10), 1.0, 1.0, 0.0),  # outside the image
        ],
    )
    def test_overlaps(self, center, w, h, expected):
        assert _rectangle_energy(self.image, center, w, h) == pytest.approx(
            expected, abs=1e-12
        )


class TestSmallestAperture:
    """
    The apertures are the smallest ones, not any that holds the energy.

    For a Gaussian the smallest ellipse with a fraction E of the energy has the
    semi-axes sigma * sqrt(-2 ln(1 - E)) along each axis; the smallest rectangle
    has sides 2 sqrt(2) sigma erfinv(sqrt(E)). The pixels (sigma of 5 or more)
    change them by well under 1%.
    """

    @pytest.mark.parametrize("sigma", [(6.0, 6.0), (5.0, 12.0), (12.0, 5.0)])
    def test_ellipse_of_a_gaussian(self, sigma):
        (a, b), area, ene = find_elliptical_aperture(_elongated_psf(*sigma), 0.91)
        k = np.sqrt(-2 * np.log(1 - 0.91))
        assert ene == pytest.approx(0.91, abs=1e-6)
        assert area == pytest.approx(np.pi * k**2 * sigma[0] * sigma[1], rel=0.01)
        assert (a, b) == pytest.approx((k * sigma[0], k * sigma[1]), rel=0.05)

    @pytest.mark.parametrize("sigma", [(6.0, 6.0), (5.0, 12.0), (12.0, 5.0)])
    def test_rectangle_of_a_gaussian(self, sigma):
        (h, w), area, ene = find_rectangular_aperture(_elongated_psf(*sigma), 0.91)
        k = 2 * np.sqrt(2) * erfinv(np.sqrt(0.91))
        assert ene == pytest.approx(0.91, abs=1e-6)
        assert area == pytest.approx(k**2 * sigma[0] * sigma[1], rel=0.01)
        # w is along x (spectral), h along y (spatial)
        assert (h, w) == pytest.approx((k * sigma[1], k * sigma[0]), rel=0.05)

    @pytest.mark.parametrize(
        "finder", [find_elliptical_aperture, find_rectangular_aperture]
    )
    def test_stable_against_a_small_change_of_the_image(self, finder):
        psf = _elongated_psf(5.0, 8.0)
        rng = np.random.default_rng(1)
        noisy = psf * (1 + 1e-3 * rng.standard_normal(psf.shape))
        _, area, _ = finder(psf, 0.91)
        _, area_noisy, _ = finder(noisy, 0.91)
        assert area_noisy == pytest.approx(area, rel=2e-3)

    @pytest.mark.parametrize(
        "finder", [find_elliptical_aperture, find_rectangular_aperture]
    )
    def test_not_larger_than_the_image_needs(self, finder):
        # two lobes: the energy is far from the centre, where the old search
        # started, and the aperture must still be found and stay bounded
        psf = np.zeros((64, 64))
        psf[32, 12] = psf[32, 52] = 1.0
        (_, _), area, ene = finder(psf, 0.91)
        assert ene == pytest.approx(0.91, abs=1e-6)
        assert area < 64 * 4

    @pytest.mark.parametrize("ene", [0.0, 1.0, 91.0, -0.5])
    def test_refuses_a_fraction_outside_0_1(self, ene):
        psf = _elongated_psf(5.0, 5.0)
        for finder in (find_elliptical_aperture, find_rectangular_aperture):
            with pytest.raises(ValueError, match="between 0 and 1"):
                finder(psf, ene)
        with pytest.raises(ValueError, match="between 0 and 1"):
            find_bin_aperture(psf, ene, 3.0)

    def test_refuses_a_centre_far_from_the_image(self):
        with pytest.raises(ValueError, match="too far"):
            find_elliptical_aperture(np.ones((8, 8)), 0.9, center=(500, 500))

    def test_refuses_an_empty_image(self):
        with pytest.raises(ValueError, match="no energy"):
            find_elliptical_aperture(np.zeros((16, 16)), 0.9)


class TestFindRectangularAperture:
    def test_collects_requested_energy(self):
        psf = _gaussian_psf()
        (h, w), area, ene = find_rectangular_aperture(psf, 0.80)
        assert ene == pytest.approx(0.80, abs=0.02)
        assert area == pytest.approx(w * h)
        assert w > 0
        assert h > 0

    def test_more_energy_needs_larger_aperture(self):
        psf = _gaussian_psf()
        _, area_lo, _ = find_rectangular_aperture(psf, 0.6)
        _, area_hi, _ = find_rectangular_aperture(psf, 0.9)
        assert area_hi > area_lo


class TestFindEllipticalAperture:
    def test_collects_requested_energy(self):
        psf = _gaussian_psf()
        (a, b), area, ene = find_elliptical_aperture(psf, 0.75)
        assert ene == pytest.approx(0.75, abs=0.03)
        assert area == pytest.approx(np.pi * a * b)

    def test_area_matches_photutils_ellipse(self):
        from photutils.aperture import EllipticalAperture

        psf = _gaussian_psf()
        (a, b), area, _ = find_elliptical_aperture(psf, 0.75)
        center = (psf.shape[1] / 2, psf.shape[0] / 2)
        assert area == pytest.approx(EllipticalAperture(center, a, b).area)


class TestFindBinAperture:
    def test_collects_requested_fraction_of_the_column(self):
        psf = _gaussian_psf(shape=(41, 41), sigma=4.0)
        spatial_with = psf.shape[1]  # full spectral row
        h, area, ene = find_bin_aperture(psf, 0.85, spatial_with)
        assert ene == pytest.approx(0.85, abs=0.03)
        assert area == pytest.approx(h * spatial_with)

    def test_more_energy_needs_taller_bin(self):
        psf = _gaussian_psf()
        h_lo, _, _ = find_bin_aperture(psf, 0.6, psf.shape[1])
        h_hi, _, _ = find_bin_aperture(psf, 0.95, psf.shape[1])
        assert h_hi > h_lo

    def test_height_of_a_gaussian(self):
        psf = _elongated_psf(5.0, 6.0)
        h, _, ene = find_bin_aperture(psf, 0.91, 3.0)
        assert ene == pytest.approx(0.91, abs=1e-6)
        assert h == pytest.approx(2 * np.sqrt(2) * 6.0 * erfinv(0.91), rel=0.01)

    def test_taller_than_wide_image(self):
        # the reference is the whole column, whatever the width of the image
        psf = np.zeros((100, 10))
        psf[:, 5] = 1.0
        h, _, _ = find_bin_aperture(psf, 0.5, 1.0)
        assert h == pytest.approx(50.0, abs=1.0)

    def test_accepts_explicit_center(self):
        psf = _gaussian_psf()
        c = (psf.shape[1] / 2, psf.shape[0] / 2)
        h, _, ene = find_bin_aperture(psf, 0.8, psf.shape[1], center=c)
        assert ene == pytest.approx(0.8, abs=0.03)
        assert h > 0


class TestCentres:
    def test_psf_centre_is_the_pixel_n_half(self):
        # x (axis 1) first, as photutils wants it
        assert psf_centre((33, 45)) == (22, 16)
        assert psf_centre((32, 64)) == (32, 16)

    @pytest.mark.parametrize("n", [1, 6, 7])
    def test_whole_axis_covers_every_pixel(self, n):
        centre, size = whole_axis(n)
        assert centre - size / 2 == -0.5
        assert centre + size / 2 == n - 0.5

    @pytest.mark.parametrize(
        "find", [find_rectangular_aperture, find_elliptical_aperture]
    )
    def test_default_centre_on_odd_arrays(self, find):
        # a PSF on the pixel n // 2 of an array with an odd number of pixels
        psf = _gaussian_psf(shape=(33, 33), sigma=3.0)
        assert find(psf, 0.8) == find(psf, 0.8, center=(16, 16))
