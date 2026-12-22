import random
from typing import ClassVar

import numpy as np
from numba import get_num_threads, set_num_threads

from exosim.log import Logger

total_cpus = get_num_threads()


# Singleton Meta-Class method
# https://refactoring.guru/design-patterns/singleton/python/example


class SingletonMeta(type):
    """
    The Singleton class can be implemented in different ways in Python. Some
    possible methods include: base class, decorator, metaclass. We will use the
    metaclass because it is best suited for this purpose.
    """

    _instances: ClassVar[dict] = {}

    def __call__(cls, *args, **kwargs):
        """
        Possible changes to the value of the `__init__` argument do not affect
        the returned instance.
        """
        if cls not in cls._instances:
            instance = super().__call__(*args, **kwargs)
            cls._instances[cls] = instance
        return cls._instances[cls]


class RunConfigInit(Logger, metaclass=SingletonMeta):
    """
    Class used to propagate values through the code.

    The random seed can come from three places. In order of precedence:

    1. a seed set explicitly, in Python with ``RunConfig.random_seed = N`` or
       with the ``--seed`` option of the command line;
    2. the ``random_seed`` keyword of the main configuration file, which each
       recipe passes to :meth:`apply_config_seed`;
    3. the random seed drawn when the module is imported.

    Once a seed has been set explicitly, it stays in charge for the rest of
    the session, and the seeds of the configuration files are ignored.
    """

    _n_job = 1
    chunk_size = 2
    _random_seed = None
    _seed_is_explicit = False
    config_file_list: ClassVar[list] = []

    def __init__(self):
        self.set_log_name()

    @property
    def random_seed(self):
        return self._random_seed

    @random_seed.setter
    def random_seed(self, seed):
        self._set_seed(seed)
        self._seed_is_explicit = True

    @property
    def seed_is_explicit(self) -> bool:
        """True if the seed was set explicitly, and not by a configuration file."""
        return self._seed_is_explicit

    def _set_seed(self, seed) -> None:
        """Set the seed without changing where it came from."""
        # ExoSim draws only from random_generator; the global numpy and Python
        # generators are seeded too, for user scripts that may rely on them
        np.random.seed(seed)
        random.seed(seed)
        self._random_seed = seed

    def apply_config_seed(self, seed) -> None:
        """
        Use the seed of a configuration file, unless one was set explicitly.

        The recipes call this method with the ``random_seed`` keyword of the
        main configuration file, so that the same file gives the same random
        draws every time it is run.

        Parameters
        ----------
        seed: int, str or None
            The seed from the configuration file. ``None`` (no ``random_seed``
            keyword) leaves the current seed as it is.

        Raises
        ------
        ValueError
            If ``seed`` cannot be read as an integer.

        Examples
        --------
        With a configuration loaded by
        :class:`~exosim.tasks.load.load_options.LoadOptions` as ``main_config``:

        >>> RunConfig.apply_config_seed(
        ...     main_config.get("random_seed")
        ... )  # doctest: +SKIP

        Without the keyword the seed does not change:

        >>> from exosim.utils import RunConfig
        >>> previous = RunConfig.random_seed
        >>> RunConfig.apply_config_seed(None)
        >>> RunConfig.random_seed == previous
        True
        """
        if seed is None:
            return
        try:
            seed = int(seed)
        except (TypeError, ValueError) as e:
            raise ValueError(f"random_seed must be an integer, got {seed!r}") from e
        if self._seed_is_explicit:
            self.info(
                f"random seed {self._random_seed} set explicitly: "
                f"the configuration seed {seed} is not used"
            )
            return
        self._set_seed(seed)
        self.info(f"random seed from the configuration file: {seed}")

    @random_seed.deleter
    def random_seed(self):
        del self._random_seed

    @property
    def n_job(self):
        return self._n_job

    @n_job.setter
    def n_job(self, value):
        try:
            value = int(value)
        except (TypeError, ValueError) as e:
            raise TypeError("n_job must be an integer") from e
        value = value if value > 0 else total_cpus + value
        set_num_threads(value)
        self._n_job = value

    @property
    def random_generator(self):
        """Returns a random generator with the current random seed updated by one if the random seed is set"""
        if self.random_seed is not None:
            # moving the seed on does not change where it came from
            self._set_seed(self.random_seed + 1)
        return np.random.default_rng(seed=self.random_seed)

    def to_dict(self) -> dict:
        """
        The run settings stored in the output files.

        Returns
        -------
        dict
            ``n_job``, ``chunk_size``, ``random_seed`` and ``config_file_list``

        Examples
        --------
        >>> sorted(RunConfig.to_dict())
        ['chunk_size', 'config_file_list', 'n_job', 'random_seed']
        """
        return {
            a: getattr(self, a)
            for a in ["n_job", "chunk_size", "random_seed", "config_file_list"]
        }

    def stats(self, log=True):
        """
        It returns a dictionary with the updated run configurations.

        Parameters
        ----------
        log: bool (optional)
            if True, it prints the run configuration stats. Default is True.

        Returns
        -------

        """
        out_dict = {
            "number of available cpus": total_cpus,
            "number of used cpus": self.n_job,
            "random seed": self.random_seed,
            "chunk size (Mb)": self.chunk_size,
        }
        if log:
            self.info("-- RUN CONFIGURATION ---------")
            for key, val in out_dict.items():
                self.info(f"{key}: {val}")
            self.info("------------------------------")

        return out_dict


RunConfig = RunConfigInit()
# a different seed in every session, unless the user or the configuration sets one
RunConfig._set_seed(random.randrange(0, 2**32 - 1))
