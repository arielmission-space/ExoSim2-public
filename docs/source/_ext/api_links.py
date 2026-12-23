"""
Sphinx extension that finds the page of the names used in the ExoSim API.

The API pages document each object where it is defined, but the code often uses a
shorter name: ``exosim.log.Logger`` is the class of ``exosim.log.logger``, and
``np.ndarray`` in an annotation is ``numpy.ndarray``. Sphinx looks for the exact
name, does not find it and writes plain text instead of a link. This extension
looks for the full name before Sphinx gives up.

It is loaded by ``conf.py``, which adds ``"api_links"`` to the extensions.
"""

import importlib

# How the ExoSim code imports the packages
PREFIXES = {
    "np.": "numpy.",
    "u.": "astropy.units.",
    "matplotlib.pyplot.Axes": "matplotlib.axes.Axes",
    "matplotlib.pyplot.Figure": "matplotlib.figure.Figure",
}

# Names imported on their own
NAMES = {
    "ArrayType": "exosim.utils.types.ArrayType",
    "Path": "pathlib.Path",
    "QTable": "astropy.table.QTable",
    "Quantity": "astropy.units.Quantity",
}


def canonical_name(name):
    """
    Return the name under which an object is documented.

    Parameters
    ----------
    name: str
        name used in the code or in a docstring

    Returns
    -------
    str
        the full name, or ``name`` itself if nothing better is known

    Examples
    --------
    >>> canonical_name("np.ndarray")
    'numpy.ndarray'
    >>> canonical_name("exosim.log.Logger")
    'exosim.log.logger.Logger'
    """
    name = NAMES.get(name, name)
    for short, full in PREFIXES.items():
        if name.startswith(short):
            name = full + name[len(short) :]
    if not name.startswith("exosim."):
        return name

    parts = name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        try:
            for part in parts[i:]:
                obj = getattr(obj, part)
        except AttributeError:
            return name
        module = getattr(obj, "__module__", None) or ""
        qualified = getattr(obj, "__qualname__", None)
        if qualified and module.split(".")[0] == "exosim":
            return f"{module}.{qualified}"
        return name
    return name


def find_link(app, env, node, contnode):
    """
    Resolve a Python reference that Sphinx did not find.

    Sphinx calls it for each missing reference (``missing-reference`` event). For
    a name of another package the reference is only corrected, and intersphinx,
    which runs after this function, looks for it.

    Parameters
    ----------
    app: sphinx.application.Sphinx
        running application
    env: sphinx.environment.BuildEnvironment
        build environment
    node: sphinx.addnodes.pending_xref
        missing reference
    contnode: docutils.nodes.Element
        text of the link

    Returns
    -------
    docutils.nodes.Element or None
        the link, None if the name is not in the ExoSim pages
    """
    if node.get("refdomain") != "py" or node.get("reftype") == "mod":
        return None
    node["reftarget"] = canonical_name(node["reftarget"])
    # a type alias or a function used as a type is not in the pages as a class
    node["reftype"] = "obj"
    if not node["reftarget"].startswith("exosim."):
        return None
    return env.domains["py"].resolve_xref(
        env, node["refdoc"], app.builder, "obj", node["reftarget"], node, contnode
    )


def setup(app):
    """Register the extension, before intersphinx (whose priority is 500)."""
    app.connect("missing-reference", find_link, priority=400)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
