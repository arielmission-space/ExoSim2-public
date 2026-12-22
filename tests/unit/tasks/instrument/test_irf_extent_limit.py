"""irf_extent_pixels warns when the diffusion tails do not fit in max_extent."""

import astropy.units as u

import exosim.tasks.instrument.create_intrapixel_response_function as irf


def test_extent_is_cut_with_a_warning(monkeypatch):
    messages = []
    monkeypatch.setattr(irf.logger, "warning", messages.append)
    # a diffusion length of 10 pixels: the response is still far above 1e-6
    # of its peak 2 pixels away
    assert irf.irf_extent_pixels(18 * u.um, 180 * u.um, max_extent=2) == 2
    assert len(messages) == 1
    assert "cut" in messages[0]


def test_extent_within_the_limit_is_silent(monkeypatch):
    messages = []
    monkeypatch.setattr(irf.logger, "warning", messages.append)
    extent = irf.irf_extent_pixels(18 * u.um, 1.7 * u.um)
    assert 0 < extent < 10
    assert messages == []
