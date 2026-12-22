"""
Unit tests for the base Task class functionality.

Tests core Task behavior including parameter handling and execution.
"""

import pytest

from exosim.tasks.task import Task


class ExampleEmptyTask(Task):
    """Test task with no initialization."""

    def execute(self):
        pass


class ExampleParameterizedTask(Task):
    """Test task with parameters."""

    def __init__(self):
        self.add_task_param("foo", "Required foo parameter")
        self.add_task_param("bar", "Optional bar parameter", None)

    def execute(self):
        pass


class TestTaskCreation:
    """Test Task instantiation and basic functionality."""

    def test_empty_task_creation(self):
        """Test that empty task can be created successfully."""
        task = ExampleEmptyTask()
        assert task is not None
        assert isinstance(task, Task)

    def test_parameterized_task_creation(self):
        """Test that parameterized task can be created successfully."""
        task = ExampleParameterizedTask()
        assert task is not None
        assert isinstance(task, Task)


class TestTaskParameters:
    """Test Task parameter handling."""

    def test_missing_required_parameter_raises_error(self):
        """Test that missing required parameter raises ValueError."""
        task = ExampleParameterizedTask()
        with pytest.raises(ValueError, match="invalid_param is not a valid parameter"):
            task(
                foo=1, invalid_param=0
            )  # Missing 'bar' would be ok, but 'invalid_param' is not

    def test_valid_parameters_accepted(self):
        """Test that valid parameters are accepted."""
        task = ExampleParameterizedTask()
        # This should not raise an exception
        task(foo=1, bar=0)

    def test_optional_parameter_default(self):
        """Test that optional parameters use defaults."""
        task = ExampleParameterizedTask()
        # Should work with only required parameter
        task(foo=1)


class TestTaskExecution:
    """Test Task execution behavior."""

    def test_task_without_execute_cannot_be_created(self):
        """Task is abstract: a subclass without execute() is an error."""

        class NoExecute(Task):
            pass

        with pytest.raises(TypeError, match="execute"):
            NoExecute()
        with pytest.raises(TypeError):
            Task()

    def test_task_without_output_returns_none(self):
        """An execute() that sets no output gives None."""
        task = ExampleParameterizedTask()
        assert task(foo=1, bar=0) is None

    @pytest.mark.parametrize("super_first", [True, False, None])
    def test_super_init_keeps_the_parameters(self, super_first):
        """super().__init__() is optional, and where it is called does not
        matter: the parameters added by the subclass are kept."""

        class Double(Task):
            def __init__(self):
                if super_first:
                    super().__init__()
                self.add_task_param("x", "number to double")
                if super_first is False:
                    super().__init__()

            def execute(self):
                self.set_output(2 * self.get_task_param("x"))

        assert Double()(x=3) == 6
        with pytest.raises(ValueError, match="y is not a valid parameter"):
            Double()(y=3)

    def test_two_instances_do_not_share_parameters(self):
        class First(Task):
            def __init__(self):
                self.add_task_param("a", "a")

            def execute(self):
                pass

        class Second(Task):
            def __init__(self):
                super().__init__()
                self.add_task_param("b", "b")

            def execute(self):
                pass

        First(), Second()
        assert set(First()._task_params) == {"a"}
        assert set(Second()._task_params) == {"b"}
