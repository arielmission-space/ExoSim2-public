"""The jitter kernels add the focal plane seen at each jitter position."""

import numpy as np
import pytest

from exosim.tasks.subexposures import InstantaneousReadOut


def mean_of_jittered_frames(frame, osf, dy, dx):
    """Reference: shift the whole frame with numpy and read the pixel centres."""
    centres = slice(osf // 2, None, osf)
    total = np.zeros(frame[centres, centres].shape)
    for shift_y, shift_x in zip(dy, dx, strict=True):
        total += np.roll(frame, (-shift_y, -shift_x), axis=(0, 1))[centres, centres]
    return total / len(dy)


@pytest.mark.parametrize("osf", [1, 3, 4])
def test_kernels_match_a_rolled_focal_plane(osf):
    rng = np.random.default_rng(3)
    focal = rng.random((2, 6 * osf, 8 * osf))
    # offsets larger than a pixel, so that the edges wrap around on both sides
    dx = rng.integers(-2 * osf, 2 * osf + 1, 12)
    dy = rng.integers(-2 * osf, 2 * osf + 1, 12)
    start, end = np.array([0, 5, 7]), np.array([5, 7, 12])
    times = np.array([0, 1, 1])
    expected = np.array(
        [
            mean_of_jittered_frames(focal[t], osf, dy[a:b], dx[a:b])
            for t, a, b in zip(times, start, end, strict=True)
        ]
    )

    cube = InstantaneousReadOut.jittering_the_focalplane(
        focal, osf, start, end, dx, dy, times
    )
    np.testing.assert_allclose(cube, expected, rtol=1e-14)

    for ndr, t in enumerate(times):
        one = InstantaneousReadOut.jittering_the_focalplane_by_slice(
            focal[t], osf, start, end, dx, dy, times, np.zeros((6, 8)), ndr
        )
        np.testing.assert_array_equal(one, cube[ndr])
