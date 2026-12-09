"""
Values of the MULTIACCUM gain factors.

The gains multiply the variance of a rate (read noise variance per frame time,
photon variance per unit of signal rate), so both are pure numbers. The expected
values come from limits known without the code: correlated double sampling, the
difference of two reads, has twice the variance of one read and the photon
noise of the counts collected between them; a least-squares slope over many
single-frame groups has a photon gain of 6/5 (Rauscher et al. 2007).
"""

import astropy.units as u
import numpy as np
import pytest

from exosim.tasks.radiometric.multiaccum import Multiaccum


def gains(n, m, tf, tg):
    return Multiaccum()(parameters={"n": n, "m": m, "tf": tf, "tg": tg})


@pytest.mark.parametrize("tg", [0.3 * u.s, 1.0 * u.s, 30.0 * u.s])
def test_cds_gives_read_2_and_shot_1(tg):
    read, shot = gains(2, 1, 0.0 * u.s, tg)
    assert read == pytest.approx(2.0)
    assert np.ndim(shot) == 0
    assert not isinstance(shot, u.Quantity)
    assert shot == pytest.approx(1.0)


def test_fewer_than_two_reads_fall_back_to_cds():
    assert gains(1, 1, 0.0 * u.s, 2.0 * u.s) == pytest.approx([2.0, 1.0])


def test_up_the_ramp_single_frames():
    read, shot = gains(5, 1, 0.0 * u.s, 2.0 * u.s)
    assert read == pytest.approx(12 * 4 / (5 * 6))
    assert shot == pytest.approx(6 * 26 / (5 * 30))
    _, shot_many = gains(1000, 1, 0.0 * u.s, 2.0 * u.s)
    assert shot_many == pytest.approx(6 / 5, rel=1e-3)


def test_frame_term_depends_on_tf_over_tg_only():
    a = gains(4, 3, 1.0 * u.s, 4.0 * u.s)
    b = gains(4, 3, 10.0 * u.s, 40.0 * u.s)
    assert a == pytest.approx(b)
    # plain floats, read as the same unit
    assert gains(4, 3, 1.0, 4.0) == pytest.approx(a)
