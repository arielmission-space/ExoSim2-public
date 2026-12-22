"""A cosmic ray at the edge of the detector saturates only its own pixels."""

import re

import astropy.units as u
import h5py
import numpy as np
import pytest

from exosim.models.signal import Counts
from exosim.output import SetOutput
from exosim.tasks.detector import AddCosmicRays
from exosim.utils import RunConfig

N_FRAMES, N_ROWS, N_COLS = 300, 4, 5
WELL_DEPTH = 1000.0

# offsets (column, row) from the pixel that is hit, from the documented shapes
OFFSETS = {
    "single": [(0, 0)],
    "line_h": [(0, 0), (1, 0)],
    "line_v": [(0, 0), (0, 1)],
    "square": [(0, 0), (1, 0), (0, 1), (1, 1)],
    "cross": [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)],
    "rect_h": [(c, r) for c in range(3) for r in range(2)],
    "rect_v": [(c, r) for c in range(2) for r in range(3)],
}


@pytest.fixture
def fixed_seed():
    previous = RunConfig.random_seed
    RunConfig.random_seed = 7
    yield
    RunConfig.random_seed = previous


@pytest.mark.parametrize("shape", OFFSETS)
def test_only_the_pixels_of_the_shape_are_saturated(tmp_path, fixed_seed, shape):
    """About one event per frame on a detector of 4 x 5 pixels, so that every
    pixel is hit, the edges and the corners included. In each frame the
    saturated pixels must be those of the shape around the hit pixels, without
    the ones that fall off the detector: nothing on the opposite side."""
    parameters = {
        "detector": {
            "spatial_pix": N_ROWS,
            "spectral_pix": N_COLS,
            "well_depth": WELL_DEPTH,
            "delta_pix": 1 * u.cm,
            "cosmic_rays_rate": 1 / (N_ROWS * N_COLS) * u.ct / u.cm**2 / u.s,
            "saturation_rate": 1,
            "interaction_shapes": {shape: 1},
        }
    }
    fname = tmp_path / "cr.h5"
    with SetOutput(str(fname)).use(cache=True) as out:
        subexposures = Counts(
            spectral=np.arange(N_COLS),
            data=np.zeros((N_FRAMES, N_ROWS, N_COLS)),
            shape=(N_FRAMES, N_ROWS, N_COLS),
            cached=True,
            output=out,
            dataset_name="SubExposures",
            output_path=None,
            dtype=np.float64,
        )
        AddCosmicRays()(
            subexposures=subexposures,
            parameters=parameters,
            integration_times=np.ones(N_FRAMES),
            output=out,
        )
        data = np.array(subexposures.dataset)
    with h5py.File(fname) as f:
        events = f["cosmic rays/cosmic rays events"][()]

    expected = np.zeros_like(data)
    for event in events:
        for d_col, d_row in OFFSETS[shape]:
            col, row = event["spectral_pix"] + d_col, event["spatial_pix"] + d_row
            if 0 <= col < N_COLS and 0 <= row < N_ROWS:
                expected[event["Sub-exposure"], row, col] = WELL_DEPTH

    hits = {(e["spectral_pix"], e["spatial_pix"]) for e in events}
    assert len(hits) == N_ROWS * N_COLS
    np.testing.assert_array_equal(data, expected)

    # the table lists, for each event, the pixels of the shape on the detector
    for event in events:
        pairs = re.findall(r"\((-?\d+), (-?\d+)\)", event["saturated_pix"].decode())
        col, row = event["spectral_pix"], event["spatial_pix"]
        on_detector = {
            (col + d_col, row + d_row)
            for d_col, d_row in OFFSETS[shape]
            if 0 <= col + d_col < N_COLS and 0 <= row + d_row < N_ROWS
        }
        assert {(int(c), int(r)) for c, r in pairs} == on_detector
        assert len(pairs) == len(on_detector)
