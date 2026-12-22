import inspect
import pkgutil
from importlib import import_module

from exosim.log import with_logger

_KLASS_CACHE = {}


@with_logger
def find_klass_in_file(python_file, baseclass, logger=None):
    """
    It finds in the indicated python file a class that is a subclass of the given one.

    The classes defined in the file come first: a subclass that the file only
    imports, for instance to inherit from it, is used only if the file defines
    none. If the file defines more than one, the first in alphabetical order
    is used, as before, and a warning names it.

    Parameters
    ----------
    python_file: str
        python file name
    baseclass: class
        reference class to search for

    Returns
    -------
    class:
        class found in the python file.

    Raises
    ------
    ImportError
        If the file has no subclass of ``baseclass``.
    """

    import importlib.util

    spec = importlib.util.spec_from_file_location("foo", python_file)
    foo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(foo)

    classes = [
        m[1]
        for m in inspect.getmembers(foo, inspect.isclass)
        if m[1] is not baseclass and issubclass(m[1], baseclass)
    ]

    if len(classes) == 0:
        raise ImportError(f"No class inheriting from {baseclass} in {python_file}")

    defined_here = [c for c in classes if c.__module__ == foo.__name__]
    if defined_here:
        classes = defined_here
    if len(classes) > 1:
        logger.warning(
            f"{python_file} has {len(classes)} subclasses of {baseclass.__name__} "
            f"({', '.join(c.__name__ for c in classes)}): using {classes[0].__name__}"
        )
    return classes[0]


def load_klass(input, baseclass):
    """
    It returns a class that is a subclass of the given base class.

    Parameters
    ----------
    input: str or class
        if is a string, :func:`find_klass_in_file` is used to return the right class.
        If is a class, it checks whether it is an eligible class or not.
    baseclass: class
        reference class to search for

    Returns
    -------
    class:
        subclass of baseclass

    """

    if isinstance(input, str):
        return find_klass_in_file(input, baseclass)
    raise TypeError("task model in the wrong format")


def _find_class_in_module_recursive(
    module_path, class_name, baseclass, parent_path="", failed=None
):
    """
    Recursively search for a class in a module and its submodules.

    Parameters
    ----------
    module_path: str
        The module path to search in
    class_name: str
        The name of the class to find
    baseclass: class
        The base class that the target class should inherit from
    parent_path: str
        The parent module path (used internally for recursion)
    failed: list or None
        if a list, the modules that could not be imported are added to it, with
        the reason

    Returns
    -------
    class or None
        The found class or None if not found
    """
    full_path = f"{parent_path}.{module_path}" if parent_path else module_path
    try:
        module = import_module(full_path)

        # Check if class exists in current module
        if hasattr(module, class_name):
            klass = getattr(module, class_name)
            if inspect.isclass(klass) and issubclass(klass, baseclass):
                return klass

        # Recursively search in submodules
        if hasattr(module, "__path__"):
            for module_info in pkgutil.iter_modules(module.__path__):
                result = _find_class_in_module_recursive(
                    module_info.name, class_name, baseclass, full_path, failed
                )
                if result is not None:
                    return result

    except (AttributeError, TypeError, ImportError) as exc:
        if failed is not None:
            failed.append(f"{full_path} ({exc})")

    return None


def find_task(input, baseclass, module_path="exosim.tasks"):
    """
    It looks for a class that is a subclass of the base class indicated.

    Parameters
    ----------
    input: str or object
        can either be a string indicating a class name, a python file, or it can be a class.

    baseclass: object
        reference class

    Returns
    -------
    object

    """
    if isinstance(input, str):
        if input == baseclass.__name__:
            # import the base class
            klass = baseclass
        elif input.endswith(".py"):
            # import from file
            klass = load_klass(input, baseclass)
        else:
            # Check cache first
            cache_key = (module_path, input)
            if cache_key in _KLASS_CACHE:
                return _KLASS_CACHE[cache_key]

            # Search recursively for task class by name
            failed = []
            klass = _find_class_in_module_recursive(
                module_path, input, baseclass, failed=failed
            )

            if klass is not None:
                _KLASS_CACHE[cache_key] = klass
            else:
                msg = f"Class '{input}' not found in {module_path} modules"
                if failed:
                    msg += f". Modules that could not be imported: {'; '.join(failed)}"
                raise TypeError(msg)
    elif issubclass(input, baseclass):
        klass = input
    else:
        raise TypeError
    return klass


def find_and_run_task(parameters, key, baseclass):
    """
    It looks in the input parameters for a class that is a subclass of the base class indicated, and it initialises it.

    Parameters
    ----------
    parameters: dict
        input dictionaty
    key: str
        string indicating the keyword for the class name

    baseclass: object
        reference class

    Returns
    -------
    callable
    """
    try:
        task = find_task(parameters[key], baseclass) if key in parameters else baseclass
    except UnboundLocalError as exc:
        raise Exception(f"unable to find and instantiate a {baseclass} class") from exc
    return task()
