"""Foregrounds propagated by more than one thread."""

import time
from collections import OrderedDict

import astropy.units as u
import numpy as np
import pytest

from exosim.models.signal import Radiance, Signal
from exosim.tasks.instrument.compute_solid_angle import ComputeSolidAngle
from exosim.tasks.instrument.propagate_foregrounds import PropagateForegrounds
from exosim.utils import RunConfig

F_NUMBER = 20.0
PIXEL = 18 * u.um
WAVELENGTH = np.linspace(1, 5, 4) * u.um
TIME = np.zeros(1) * u.hr
# Solid angle of a cone with half-angle arctan(1 / 2F).
CONE = 2 * np.pi * (1 - 1 / np.sqrt(1 + 1 / (4 * F_NUMBER**2)))
SOLID_ANGLES = {
    "radiance_0": ({}, CONE),
    "radiance_1": ({"solid_angle": "pi-omega_pix"}, np.pi - CONE),
    "radiance_2": ({"solid_angle": "pi"}, np.pi),
    "radiance_3": ({"solid_angle": 0.5 * u.sr}, 0.5),
}


@pytest.mark.parametrize("n_threads", [1, 4])
def test_each_surface_keeps_its_solid_angle(monkeypatch, n_threads):
    # A thread that waits before it takes its result gives the others the time to
    # replace it, if they share the task.
    take_output = ComputeSolidAngle.get_output

    def take_output_later(self):
        time.sleep(0.05)
        return take_output(self)

    monkeypatch.setattr(ComputeSolidAngle, "get_output", take_output_later)
    monkeypatch.setattr(RunConfig, "_n_job", n_threads)
    shape = (1, 1, WAVELENGTH.size)
    light_path = OrderedDict(
        (
            name,
            Radiance(
                spectral=WAVELENGTH,
                time=TIME,
                data=np.ones(shape) * u.W / u.m**2 / u.um / u.sr,
                metadata=metadata,
            ),
        )
        for name, (metadata, _) in SOLID_ANGLES.items()
    )
    responsivity = Signal(
        spectral=WAVELENGTH, time=TIME, data=np.full(shape, 2.0) * u.ct / u.J
    )

    result = PropagateForegrounds()(
        light_path=light_path,
        responsivity=responsivity,
        parameters={"Fnum_x": F_NUMBER, "detector": {"delta_pix": PIXEL}},
    )

    area = PIXEL.to_value(u.m) ** 2
    for name, (_, solid_angle) in SOLID_ANGLES.items():
        signal = (result[name].data * result[name].data_units).to(u.ct / u.s / u.um)
        np.testing.assert_allclose(
            signal.value, 2.0 * area * solid_angle, rtol=1e-9, err_msg=name
        )
