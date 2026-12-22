"""Which frames of a chunk receive the astronomical signal model.

The model of EstimatePlanetarySignal has one column per sub-exposure, from
start_t to end_t included (end_t is the index of the last model time). A chunk
must be cut to those frames, or dropped when it has none of them.
"""

import pytest

from exosim.tasks.astrosignal import ApplyAstronomicalSignal

START, END = 10, 20  # model on frames 10..20, both included


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [
        (slice(12, 18, 1), slice(12, 18, 1)),  # inside
        (slice(5, 15, 1), slice(10, 15, 1)),  # across the start
        (slice(15, 25, 1), slice(15, 21, 1)),  # across the end: frame 20 included
        (slice(0, 30, 1), slice(10, 21, 1)),  # around the whole model
        (slice(10, 11, 1), slice(10, 11, 1)),  # the first frame alone
        (slice(20, 21, 1), slice(20, 21, 1)),  # the last frame alone
        (slice(20, 30, 1), slice(20, 21, 1)),  # starts on the last frame
        (slice(0, 10, 1), None),  # ends just before the start
        (slice(21, 30, 1), None),  # starts just after the end
        (slice(0, 5, 1), None),
        (slice(25, 30, 1), None),
    ],
)
def test_select_chunk_range(chunk, expected):
    assert ApplyAstronomicalSignal().select_chunk_range(chunk, START, END) == expected


def test_frames_are_counted_once_across_chunks():
    """Cutting the timeline in chunks of any size gives each model frame once."""
    for size in (1, 2, 3, 7, 11, 40):
        frames = []
        for first in range(0, 40, size):
            cut = ApplyAstronomicalSignal().select_chunk_range(
                slice(first, min(first + size, 40), 1), START, END
            )
            if cut is not None:
                frames += list(range(cut.start, cut.stop))
        assert frames == list(range(START, END + 1)), size


def test_model_must_have_one_column_per_frame():
    """A model whose length does not match its timeline is refused at once."""
    from types import SimpleNamespace

    import astropy.units as u
    import numpy as np

    n = 10
    integration = np.full(n, 2.0) * u.s
    subexposures = SimpleNamespace(
        time=np.arange(n) * 10.0,
        time_units=u.s,
        metadata={"integration_times": integration},
    )
    timeline = (np.arange(3, 7) * 10.0 + 1.0) * u.s  # mid-times of frames 3..6
    with pytest.raises(ValueError, match=r"5 time steps.*3 to 6"):
        ApplyAstronomicalSignal()(
            model=np.ones((2, 5)),
            subexposures=subexposures,
            focal_plane=None,
            ils=None,
            timeline=timeline,
            source=None,
            ch_parameters={},
        )
