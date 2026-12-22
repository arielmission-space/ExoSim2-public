"""Cropping of the PAOS PSF cubes to the aperture with the energy asked for."""

import numpy as np
import pytest

from exosim.tasks.instrument import LoadPsfPaos


def _gaussian(sigma, shape):
    y, x = (np.arange(n) - n // 2 for n in shape)
    image = np.exp(-0.5 * (y[:, None] ** 2 + x[None, :] ** 2) / sigma**2)
    return image / image.sum()


def _crop(cube, **kwargs):
    task = LoadPsfPaos()
    task.set_log_name()
    return task.crop_image_stack(cube, **kwargs)


@pytest.mark.parametrize("sigma", [2.0, 2.7, 3.1, 4.0])
@pytest.mark.parametrize("shape", [(61, 61), (60, 60), (61, 80)])
def test_psf_stays_centred_and_keeps_the_energy(sigma, shape):
    cube = np.broadcast_to(_gaussian(sigma, shape), (3, 2, *shape))
    cropped = _crop(cube, ene=0.9, time_iteration=True)
    image = cropped[0, 0]
    assert image.size < shape[0] * shape[1]
    peak = np.unravel_index(np.argmax(image), image.shape)
    assert peak == (image.shape[0] // 2, image.shape[1] // 2)
    assert image.sum() >= 0.9 - 1e-9


def test_the_largest_time_step_sets_the_window():
    small, large = (_gaussian(s, (61, 61)) for s in (2.0, 4.0))
    both = _crop(np.array([[small], [large]]), ene=0.9)
    alone = _crop(large[None], ene=0.9)
    assert both.shape[-2:] == alone.shape[-2:]


def test_an_aperture_as_large_as_the_image_keeps_it_all():
    cube = np.ones((1, 9, 9)) / 81
    assert _crop(cube, ene=0.9999).shape == (1, 9, 9)


@pytest.mark.parametrize("axes", [(2,), (3, 2)], ids=["static", "with time"])
def test_time_axis_is_recognised_from_the_shape(axes):
    cube = np.broadcast_to(_gaussian(4.0, (61, 61)), (*axes, 61, 61))
    cropped = _crop(cube, ene=0.9)
    assert cropped.shape[:-2] == axes
    assert cropped.shape[-1] < 61
