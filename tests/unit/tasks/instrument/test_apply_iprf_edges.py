"""The intrapixel convolution does not carry light from one edge of the
focal plane to the other, whatever the method."""

import astropy.units as u
import numpy as np
import pytest

from exosim.tasks.instrument.apply_intra_pixel_response_function import (
    ApplyIntraPixelResponseFunction,
)
from exosim.tasks.instrument.create_intrapixel_response_function import (
    CreateIntrapixelResponseFunction,
)


@pytest.mark.parametrize(
    "method", ["fftconvolve", "convolve", "ndimage.convolve", "fast_convolution"]
)
def test_light_at_one_edge_stays_there(method):
    osf = 3
    detector = {
        "oversampling": osf,
        "delta_pix": 18 * u.um,
        "diffusion_length": 1.7 * u.um,
        "intra_pix_distance": 0 * u.um,
    }
    kernel, kernel_delta = CreateIntrapixelResponseFunction()(
        parameters={"detector": detector}
    )
    task = ApplyIntraPixelResponseFunction()
    task.set_log_name()
    func, kwargs = task.select_convoltion_func(
        method, kernel, kernel_delta, 18 * u.um / osf
    )
    image = np.zeros((10 * osf, 10 * osf))
    image[:, 0] = 1.0  # light on the first column only
    out = func(image, **kwargs)
    # nothing reaches the far half of the plane
    assert np.abs(out[:, 5 * osf :]).max() < 1e-12
