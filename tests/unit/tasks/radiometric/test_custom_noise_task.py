"""A custom noise computed by a task, together with other contributions."""

from collections import OrderedDict

import astropy.units as u
import numpy as np

from exosim.tasks.radiometric import ComputeCustomNoise

TASK = """
import numpy as np
import astropy.units as u
from astropy.table import QTable
from exosim.tasks.radiometric import ComputeCustomNoise

class FromTask(ComputeCustomNoise):
    def model(self, wl, description, radiometric_table):
        noise = 4.0 * np.ones(wl.size) * u.hr**0.5
        return QTable({"task_noise": noise}), noise
"""


def test_a_task_keeps_the_contributions_before_it(tmp_path):
    path = tmp_path / "noise.py"
    path.write_text(TASK)
    custom = OrderedDict(
        constant={"name": "constant", "noise_level": 3.0},
        from_task={"name": "from_task", "task": str(path)},
    )
    table, total = ComputeCustomNoise()(
        wavelength=np.array([1.0, 2.0]) * u.um,
        description={"radiometric": {"custom_noise": custom}},
    )
    assert table.colnames == ["constant_noise", "task_noise"]
    np.testing.assert_allclose(total.to_value(u.hr**0.5), 5.0)
