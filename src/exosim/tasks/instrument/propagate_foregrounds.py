import astropy.units as u
from joblib import Parallel, delayed

from exosim.tasks.task import Task
from exosim.utils import RunConfig

from .compute_solid_angle import ComputeSolidAngle


class PropagateForegrounds(Task):
    """
    it propagates the foreground through the channel.

    Returns
    -------
    `~collections.OrderedDict`
        dictionary of :class:`~exosim.models.signal.Radiance` and :class:`~exosim.models.signal.Dimensionless`,
        representing the radiance and efficiency of the path.
    """

    def __init__(self):
        """
        Parameters
        __________
        light_path: `~collections.OrderedDict`
            dictionary of :class:`~exosim.models.signal.Radiance` and :class:`~exosim.models.signal.Dimensionless`,
            representing the radiance and efficiency of the path.
        responsivity:  :class:`~exosim.models.signal.Signal`
            channel responsivity
        parameters: dict
            channel parameter dictionary. This is usually parsed from :class:`~exosim.tasks.load.load_options.LoadOptions`
        """

        self.add_task_param("light_path", "sources dictionary")
        self.add_task_param("responsivity", "channel responsivity")
        self.add_task_param("parameters", "channel parameters dict")

    def execute(self):
        light_path = self.get_task_param("light_path")
        parameters = self.get_task_param("parameters")
        responsivity = self.get_task_param("responsivity")

        # A task keeps its input and its output in itself, so one object cannot be used
        # by several threads: the solid angles are computed before starting them.
        compute_solid_angle = ComputeSolidAngle()
        solid_angles = {
            rad: compute_solid_angle(
                parameters=parameters, other_parameters=light_path[rad].metadata
            )
            for rad in light_path
            if "radiance" in rad
        }
        Parallel(n_jobs=RunConfig.n_job, require="sharedmem")(
            delayed(self._propagate)(rad, solid_angle, responsivity, light_path)
            for rad, solid_angle in solid_angles.items()
        )

        self.set_output(light_path)

    def _propagate(self, rad, solid_angle, responsivity, light_path):
        """Turn a radiance of the path into the signal on the detector, in place.

        The radiance is multiplied by the responsivity and by the solid angle seen by
        a pixel times the pixel area.

        Parameters
        ----------
        rad: str
            key of the radiance in ``light_path``.
        solid_angle: :class:`~astropy.units.Quantity`
            solid angle times pixel area, from
            :class:`~exosim.tasks.instrument.compute_solid_angle.ComputeSolidAngle`.
        responsivity: :class:`~exosim.models.signal.Signal`
            channel responsivity.
        light_path: `~collections.OrderedDict`
            radiances and efficiencies of the path.

        Raises
        ------
        astropy.units.UnitConversionError
            if the result is not in counts per second and micron.
        """
        light_path[rad] *= solid_angle * responsivity
        light_path[rad].to(u.ct / u.s / u.um)
