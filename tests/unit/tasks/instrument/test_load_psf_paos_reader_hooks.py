"""PAOS PSF loader: the reading of the file is separate from the resampling.

A subclass that reads another file layout only replaces three hooks
(``_psf_keys``, ``load_wl_sampled`` and ``_read_image``) and gets the same
resampled PSFs, on the sampled and on the PRF path, as the PAOS loader on a
PAOS file holding the same images.
"""

from typing import ClassVar

import astropy.units as u
import h5py
import numpy as np
import pytest

from exosim.tasks.instrument.load_psf_paos import LoadPsfPaos

WLS_UM = (0.7, 0.9)
PIX0, PIX1 = 0.6e-6, 0.4e-6  # pitch of array axis 0 and axis 1 (m)


def _images(m=65):
    """Two elliptical Gaussian PSFs, one per wavelength, wider at 0.9 um."""
    c = m // 2
    i, j = np.indices((m, m))
    out = []
    for k, wl in enumerate(WLS_UM):
        s0, s1 = 2.0 * wl, 3.0 * wl  # um
        x0, x1 = (i - c) * PIX0 * 1e6, (j - c) * PIX1 * 1e6
        img = np.exp(-0.5 * ((x0 / s0) ** 2 + (x1 / s1) ** 2))
        out.append(img / img.sum() * (0.98 - 0.01 * k))
    return out


def _paos_file(path, images):
    """The images in the PAOS layout (amplitude, axis 0 sampled with ``dy``)."""
    with h5py.File(path, "w") as f:
        for wl, img in zip(WLS_UM, images, strict=True):
            g = f.create_group(f"{wl}").create_group("S01")
            g["amplitude"] = np.sqrt(img)
            g["dy"] = PIX0
            g["dx"] = PIX1
            g["wl"] = wl * 1e-6
    return path


def _other_file(path, images):
    """The same images in another layout: groups named in nm, several
    realisations per wavelength, pitch in micron as attributes."""
    with h5py.File(path, "w") as f:
        f["notes"] = "not a wavelength"
        for wl, img in zip(WLS_UM, images, strict=True):
            d = f.create_dataset(
                f"{int(wl * 1000)}/cube", data=np.stack([0 * img, img])
            )
            d.attrs["wl_nm"] = wl * 1000
            d.attrs["pitch0_um"] = PIX0 * 1e6
            d.attrs["pitch1_um"] = PIX1 * 1e6
    return path


class OtherLayout(LoadPsfPaos):
    """Reads ``_other_file``; the realisation comes from the parameters."""

    seen_parameters: ClassVar[list] = []

    def _psf_keys(self, data):
        return [k for k in data if k.isdigit()]

    @staticmethod
    def load_wl_sampled(wl, data):
        return float(data[wl]["cube"].attrs["wl_nm"]) * 1e-9

    def _read_image(self, wl, data, parameters):
        self.seen_parameters.append(parameters)
        d = data[wl]["cube"]
        index = parameters["psf"]["realisation"]
        return (
            d[index],
            d.attrs["pitch0_um"] * u.um,
            d.attrs["pitch1_um"] * u.um,
        )


def _parameters():
    return {
        "detector": {
            "spatial_pix": 8,
            "spectral_pix": 8,
            "delta_pix": 3.0 * u.um,
            "oversampling": 3,
        },
        "psf": {"realisation": 1, "time_dependence": False},
    }


def _task(klass):
    task = klass()
    task.set_log_name()
    return task


@pytest.fixture
def files(tmp_path):
    images = _images()
    return (
        _paos_file(tmp_path / "paos.h5", images),
        _other_file(tmp_path / "other.h5", images),
    )


def test_sampled_path_matches_the_paos_loader(files):
    paos, other = files
    wl = np.linspace(0.6, 1.0, 9) * u.um
    tt = np.array([0.0]) * u.hr
    expected = _task(LoadPsfPaos).model(str(paos), _parameters(), wl, tt)
    got = _task(OtherLayout).model(str(other), _parameters(), wl, tt)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)
    assert got.sum() > 0


def test_prf_path_matches_the_paos_loader(files):
    paos, other = files
    wls_e, cube_e = _task(LoadPsfPaos).load_fine_psf(str(paos), _parameters(), 5)
    wls_g, cube_g = _task(OtherLayout).load_fine_psf(str(other), _parameters(), 5)
    np.testing.assert_allclose(wls_g, wls_e)
    np.testing.assert_allclose(cube_g, cube_e, rtol=1e-10, atol=1e-15)


def test_read_image_receives_the_channel_parameters(files):
    _, other = files
    OtherLayout.seen_parameters.clear()
    params = _parameters()
    _task(OtherLayout).load_fine_psf(str(other), params, 5)
    assert OtherLayout.seen_parameters
    assert all(p is params for p in OtherLayout.seen_parameters)


def test_paos_reader_hooks_read_the_paos_layout(files):
    paos, _ = files
    task = _task(LoadPsfPaos)
    with h5py.File(paos, "r") as data:
        assert sorted(task._psf_keys(data)) == ["0.7", "0.9"]
        ima, d0, d1 = task._read_image("0.9", data, _parameters())
    np.testing.assert_allclose(ima, _images()[1])
    assert d0.to_value(u.m) == pytest.approx(PIX0)
    assert d1.to_value(u.m) == pytest.approx(PIX1)
