"""
Unit tests for ExoSim utility modules.

This module tests various utility functions including:
- find_klass_in_file: Dynamic class loading from files
- load_klass: Class loading utilities
- find_task: Task class discovery
- find_and_run_task: Task instantiation
"""

import sys

import pytest

from exosim.utils.klass_factory import find_and_run_task, find_task


class TestFindTask:
    """Test find_task function for task discovery."""

    def test_find_task_by_name(self):
        """Test find_task with task name."""
        try:
            from exosim.tasks.task import Task

            # Test finding base task class by name
            result_class = find_task("Task", Task)
            assert result_class is Task

        except ImportError:
            pytest.skip("ExoSim Task class not available")

    def test_find_task_with_class(self):
        """Test find_task with actual class object."""
        try:
            from exosim.tasks.task import Task

            # Test with class object directly
            result_class = find_task(Task, Task)
            assert result_class is Task

        except ImportError:
            pytest.skip("ExoSim Task class not available")

    def test_find_task_invalid_input(self):
        """Test find_task with invalid input."""
        try:
            from exosim.tasks.task import Task

            # Test with invalid input type
            with pytest.raises(TypeError):
                find_task(123, Task)

        except ImportError:
            pytest.skip("ExoSim Task class not available")

    def test_find_task_nonexistent_class(self):
        """Test find_task with nonexistent class name."""
        try:
            from exosim.tasks.task import Task

            # Test with nonexistent task class name
            with pytest.raises(TypeError, match=r"not found in exosim.tasks"):
                find_task("NonexistentTaskClass", Task)

        except ImportError:
            pytest.skip("ExoSim Task class not available")


class TestFindAndRunTask:
    """Test find_and_run_task function for task instantiation."""

    def test_find_and_run_task_basic(self):
        """Test basic find_and_run_task functionality."""
        try:
            from exosim.tasks.task import Task

            class ConcreteTask(Task):
                def execute(self):
                    pass

            parameters = {"task": "ConcreteTask"}

            # Should return an instance of the base class named in the parameters
            result_instance = find_and_run_task(parameters, "task", ConcreteTask)
            assert isinstance(result_instance, ConcreteTask)

        except ImportError:
            pytest.skip("ExoSim Task class not available")

    def test_find_and_run_task_default_class(self):
        """Test find_and_run_task with default class when key missing."""
        try:
            from exosim.tasks.task import Task

            class ConcreteTask(Task):
                def execute(self):
                    pass

            parameters = {}  # No task key

            # Should use the default base class
            result_instance = find_and_run_task(parameters, "missing_key", ConcreteTask)
            assert isinstance(result_instance, ConcreteTask)

        except ImportError:
            pytest.skip("ExoSim Task class not available")

    def test_find_and_run_task_invalid_parameters(self):
        """Test find_and_run_task with invalid parameters."""
        try:
            from exosim.tasks.task import Task

            parameters = {"task": "InvalidTaskClass"}

            # Should raise TypeError for invalid task class
            with pytest.raises(TypeError, match=r"not found in exosim.tasks"):
                find_and_run_task(parameters, "task", Task)

        except ImportError:
            pytest.skip("ExoSim Task class not available")


class TestUtilsImports:
    """Test utility module imports and availability."""

    def test_essential_imports_available(self):
        """Test that essential utility imports are available."""
        try:
            from exosim.utils import checks

            assert hasattr(checks, "check_units")
        except ImportError:
            pytest.skip("ExoSim utils.checks not available")

    def test_klass_factory_imports(self):
        """Test klass_factory module imports."""
        try:
            from exosim.utils.klass_factory import find_and_run_task, find_task

            assert callable(find_task)
            assert callable(find_and_run_task)
        except ImportError:
            pytest.skip("ExoSim klass_factory not available")

    def test_task_module_availability(self):
        """Test that task modules are available."""
        try:
            from exosim.tasks.task import Task

            assert Task is not None
        except ImportError:
            pytest.skip("ExoSim task modules not available")


class TestUtilsErrorHandling:
    """Test error handling in utility functions."""

    def test_find_task_error_messages(self):
        """Test that find_task provides helpful error messages."""
        try:
            from exosim.tasks.task import Task

            # Test with invalid class name
            with pytest.raises(TypeError) as exc_info:
                find_task("CompletelyInvalidClassName", Task)

            # Error message should be informative
            error_msg = str(exc_info.value).lower()
            assert "not found" in error_msg or "invalid" in error_msg

        except ImportError:
            pytest.skip("ExoSim Task class not available")

    def test_graceful_degradation(self):
        """Test that utilities degrade gracefully on errors."""
        try:
            from exosim.tasks.task import Task

            # Test with various invalid inputs
            with pytest.raises(TypeError):
                find_task(None, Task)

        except ImportError:
            pytest.skip("ExoSim Task class not available")


class TestUtilsCompatibility:
    """Test utility function compatibility across Python versions."""

    def test_python_version_compatibility(self):
        """Test that utilities work with current Python version."""
        # Basic functionality should work in Python 3.12+
        assert sys.version_info >= (3, 12), "ExoSim requires Python 3.12+"

        # Test basic import functionality
        try:
            from exosim.utils.klass_factory import find_task

            assert callable(find_task)
        except ImportError:
            pytest.skip("ExoSim klass_factory not available")

    def test_module_loading_mechanism(self):
        """Test the underlying module loading mechanism."""
        # Test that importlib works as expected
        import importlib

        # Test dynamic import of standard library
        collections_module = importlib.import_module("collections")
        assert hasattr(collections_module, "OrderedDict")

        # Test getattr functionality
        OrderedDict = collections_module.OrderedDict
        from collections import OrderedDict as ExpectedOrderedDict

        assert OrderedDict is ExpectedOrderedDict


class TestFindKlassInFile:
    """A custom task file gives the class it defines, not one it imports."""

    def _write(self, tmp_path, body):
        path = tmp_path / "custom_task.py"
        path.write_text(body)
        return str(path)

    def test_defined_class_wins_over_imported_subclass(self, tmp_path):
        from exosim.tasks.load import LoadOpticalElement, LoadOpticalElementHDF5
        from exosim.utils.klass_factory import find_klass_in_file

        # the imported HDF5 loader sorts before the user's class
        path = self._write(
            tmp_path,
            "from exosim.tasks.load import LoadOpticalElementHDF5\n\n"
            "class ZMyLoader(LoadOpticalElementHDF5):\n    pass\n",
        )
        klass = find_klass_in_file(path, LoadOpticalElement)
        assert klass.__name__ == "ZMyLoader"
        assert klass is not LoadOpticalElementHDF5

    def test_file_that_only_imports_a_subclass(self, tmp_path):
        from exosim.tasks.load import LoadOpticalElement, LoadOpticalElementHDF5
        from exosim.utils.klass_factory import find_klass_in_file

        path = self._write(
            tmp_path, "from exosim.tasks.load import LoadOpticalElementHDF5\n"
        )
        assert find_klass_in_file(path, LoadOpticalElement) is LoadOpticalElementHDF5

    def test_file_without_subclass_raises(self, tmp_path):
        from exosim.tasks.load import LoadOpticalElement
        from exosim.utils.klass_factory import find_klass_in_file

        path = self._write(tmp_path, "class Other:\n    pass\n")
        with pytest.raises(ImportError, match="No class inheriting"):
            find_klass_in_file(path, LoadOpticalElement)


def test_a_module_that_cannot_be_imported_is_named(tmp_path, monkeypatch):
    """A broken module must not look like a class that does not exist."""
    from exosim.tasks.task import Task

    package = tmp_path / "broken_tasks"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "mine.py").write_text("import a_package_that_is_missing\n")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(
        TypeError, match=r"broken_tasks\.mine.*a_package_that_is_missing"
    ):
        find_task("MyTask", Task, module_path="broken_tasks")
