"""The convolution of the signal model with the intrapixel response.

Outside the detector there are no samples. The convolution is normalised by the
kernel weight that falls on the detector, so a flat model stays flat at the
edges, and the pixels whose kernel is entirely on the detector are the plain
convolution, bit for bit.
"""

import numpy as np
import pytest
from scipy.signal import convolve

from exosim.tasks.astrosignal.apply_astronomical_signal import convolve_intrapixel

# an even kernel, like the one of the example channels
KERNEL = np.array([0, 2e-4, 3e-3, 4.14e-2, 2.086e-1, 2.468e-1])
KERNEL = np.concatenate([KERNEL, KERNEL[::-1]])
KERNEL /= KERNEL.sum()


def test_flat_model_stays_one_at_the_edges():
    flat = np.ones((3, 64))
    np.testing.assert_allclose(
        convolve_intrapixel(flat, KERNEL), 1.0, rtol=0, atol=1e-15
    )


def test_interior_is_the_plain_convolution_bit_for_bit():
    rng = np.random.default_rng(1)
    model = 1 - 0.02 * rng.random((4, 80))
    out = convolve_intrapixel(model, KERNEL)
    n = KERNEL.size
    for t in range(model.shape[0]):
        plain = convolve(model[t], KERNEL, mode="same")
        np.testing.assert_array_equal(out[t, n:-n], plain[n:-n])


def test_edge_follows_a_linear_model():
    """A linear model is reproduced at the edges to the kernel's own smoothing."""
    x = 1 - 0.015 * (1 + 0.2 * np.linspace(0, 1, 160))
    out = convolve_intrapixel(x[np.newaxis, :], KERNEL)[0]
    # at the edge the mean takes samples from one side only, so it can move
    # by the slope over a kernel length; the plain convolution was off by 4.4%
    tolerance = abs(x[1] - x[0]) * KERNEL.size
    assert out[-1] == pytest.approx(x[-1], abs=tolerance)
    assert out[0] == pytest.approx(x[0], abs=tolerance)
    plain = convolve(x, KERNEL, mode="same")
    assert abs(plain[0] - x[0]) > 100 * tolerance


def test_input_is_not_modified():
    model = np.full((2, 30), 0.98)
    copy = model.copy()
    convolve_intrapixel(model, KERNEL)
    np.testing.assert_array_equal(model, copy)
