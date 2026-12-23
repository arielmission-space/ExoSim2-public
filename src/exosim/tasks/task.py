from abc import ABCMeta, abstractmethod
from typing import Any

from exosim.utils.timed_class import TimedClass


class Task(TimedClass, metaclass=ABCMeta):
    """
    *Abstract class*

    Base class for tasks. A task declares its inputs in ``__init__`` with
    :meth:`~exosim.tasks.task.Task.add_task_param`, does its work in :meth:`~exosim.tasks.task.Task.execute` and returns the
    result with :meth:`~exosim.tasks.task.Task.set_output`. Calling the task with keyword arguments runs
    :meth:`~exosim.tasks.task.Task.execute` and returns the output.

    A subclass must define :meth:`~exosim.tasks.task.Task.execute`: without it, creating the task raises
    :class:`TypeError`. Calling ``super().__init__()`` in the ``__init__`` of a
    subclass is not needed, and when it is there, before or after
    :meth:`~exosim.tasks.task.Task.add_task_param`, the parameters are kept.

    Examples
    --------
    >>> class Double(Task):
    ...     def __init__(self):
    ...         self.add_task_param("x", "number to double")
    ...
    ...     def execute(self):
    ...         self.set_output(2 * self.get_task_param("x"))
    >>> Double()(x=3)
    6
    """

    _output = None
    _task_input = None
    _task_params = None

    def __init__(self):
        """
        Class initialisation: it starts the logger and the timers. The inputs,
        the parameters and the output start from the class defaults, so the
        parameters already added by a subclass are kept.
        """
        super().__init__()

    @abstractmethod
    def execute(self) -> None:
        """
        Class execution. It runs on call and executes all the task actions returning the outputs.
        It requires the input with correct keywords
        """

    def __call__(self, **kwargs):
        self.set_log_name()
        self._task_input = kwargs
        self._validate_input_params()
        self._populate_empty_param()
        self.trace("called")
        self.execute()
        self.trace("exited")
        return self.get_output()

    def _validate_input_params(self) -> None:
        for key in self._task_input:
            if key not in self._task_params:
                self.error(f"Unexpected Task input parameter: {key}")
                raise ValueError(f"{key} is not a valid parameter")

    def _populate_empty_param(self) -> None:
        for key in self._task_params:
            if key not in self._task_input:
                self._task_input[key] = self._task_params[key]["default"]

    def get_output(self) -> Any:
        """Returns the output values."""
        return self._output

    def set_output(self, product: Any) -> None:
        """It sets the values to return."""
        self._output = product

    def get_task_param(self, paramName: str) -> Any:
        """It get the value from the task parameter."""
        return self._task_input[paramName]

    def add_task_param(
        self, param_name: str, param_description: str, default: Any = None
    ) -> None:
        """It adds a parameter for the task."""
        if self._task_params is None:
            self._task_params = {}
        self._task_params[param_name] = {
            "parameters": param_description,
            "default": default,
        }
