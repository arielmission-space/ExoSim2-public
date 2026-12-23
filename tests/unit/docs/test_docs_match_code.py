"""
The documentation has to match the code.

A renamed keyword, class or option leaves the old name behind in the docs, and
nobody notices until a user copies the example. These tests read the pages of
``docs/source`` (without the changelog, which describes older versions, and the
generated API pages) and the README, and look for:

- cross-references to ExoSim classes, functions and modules that do not exist,
  also in the docstrings of the code;
- Python examples that do not compile, import a name that is not there or pass
  an argument the task or the function does not take;
- ``exosim`` commands with an unknown option;
- XML keywords that neither the code nor the examples use;
- paths of the repository that do not exist.

The examples are read, not run: a wrong value or a wrong explanation is not
found here.
"""

import argparse
import ast
import importlib
import inspect
import re
import shlex
import textwrap
from pathlib import Path

import click
import pytest

from exosim import exosim as cli_module
from exosim.plots import plotter
from exosim.tasks.task import Task

REPO = Path(__file__).resolve().parents[3]
DOCS = REPO / "docs" / "source"

pytestmark = pytest.mark.skipif(
    not DOCS.is_dir(), reason="the documentation is not in this copy of ExoSim"
)

# Keywords that the custom-task and configuration pages invent for their examples
INVENTED_KEYWORDS = {"__CustomKeyword", "another_keyword", "wl_0", "A", "B", "C"}

# Written when ExoSim is built, so a fresh copy does not have it
GENERATED_FILES = {"src/exosim/_version.py"}

COMMANDS = {
    "exosim-focalplane": cli_module.focalplane,
    "exosim-radiometric": cli_module.radiometric,
    "exosim-sub-exposures": cli_module.subexposures,
    "exosim-ndrs": cli_module.ndrs,
}


def pages():
    """Return ``{path relative to the repository: text}`` of the pages to check."""
    paths = [
        path
        for path in sorted(DOCS.rglob("*.rst"))
        if path.name != "CHANGELOG.rst" and "api" not in path.relative_to(DOCS).parts
    ]
    return {
        str(path.relative_to(REPO)): path.read_text(encoding="utf-8")
        for path in [*paths, REPO / "README.md"]
    }


def resolve(name):
    """
    Return the object that a dotted name points at.

    Raises
    ------
    LookupError
        if no module, class or attribute has that name.
    """
    parts = name.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ModuleNotFoundError:
            continue
        try:
            for part in parts[i:]:
                obj = getattr(obj, part)
        except AttributeError:
            break
        return obj
    raise LookupError(name)


def code_blocks(text, language):
    """Return ``[(line, code)]`` for the ``code-block`` directives of a language."""
    lines = text.splitlines()
    blocks = []
    for start, line in enumerate(lines):
        match = re.match(rf"( *)\.\. code-block:: {language}\s*$", line)
        if not match:
            continue
        body = []
        for following in lines[start + 1 :]:
            indent = len(following) - len(following.lstrip())
            if following.strip() and indent <= len(match[1]):
                break
            body.append(following)
        # the options of the directive come before the first empty line
        while body and body[0].strip():
            body.pop(0)
        blocks.append((start + 1, textwrap.dedent("\n".join(body))))
    return blocks


def reference_problems(text):
    """Return the ExoSim cross-references of a page that do not resolve."""
    problems = []
    for role, name in re.findall(r":(\w+):`[^`<]*?<?[~!]?(exosim\.[\w.]+)>?`", text):
        # an attribute may exist only on the instances, so its class is checked
        target = name.rsplit(".", 1)[0] if role == "attr" else name
        try:
            resolve(target)
        except LookupError:
            problems.append(f":{role}: {name}")
    return problems


def accepted_arguments(function):
    """
    Return the keyword arguments a function or a class takes, None if any.

    ``function`` can also be an instance of a task, whose arguments are the ones
    declared with ``add_task_param``.
    """
    if isinstance(function, Task):
        return set(function._task_params)
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return None
    if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        return None
    return set(parameters)


def python_problems(code):
    """Return what does not match ExoSim in a Python example."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [f"syntax error: {error}"]

    problems = []
    names = {}

    def lookup(node):
        """Return the ExoSim object an expression points at, None if unknown."""
        if isinstance(node, ast.Name):
            return names.get(node.id)
        if isinstance(node, ast.Attribute):
            owner = lookup(node.value)
            if owner is None or isinstance(owner, Task):
                return None
            if not hasattr(owner, node.attr):
                # `import exosim.a` binds `exosim`, whose submodules load later
                try:
                    return resolve(f"{owner.__name__}.{node.attr}")
                except (AttributeError, LookupError):
                    problems.append(f"{ast.unparse(node)} does not exist")
                    return None
            return getattr(owner, node.attr)
        return None

    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            wanted = [(a.name, a.asname or a.name.split(".")[0], a) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            wanted = [
                (f"{node.module}.{a.name}", a.asname or a.name, a) for a in node.names
            ]
        else:
            continue
        for name, bound, alias in wanted:
            if name.split(".")[0] != "exosim":
                continue
            try:
                obj = resolve(name)
            except LookupError:
                problems.append(f"cannot import {name}")
                continue
            whole = isinstance(node, ast.Import) and not alias.asname
            names[bound] = resolve(bound) if whole else obj

    # `task = SomeTask()`: from here on, `task` stands for the instance
    for node in nodes:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            made = lookup(node.value.func)
            target = node.targets[0]
            if (
                inspect.isclass(made)
                and issubclass(made, Task)
                and isinstance(target, ast.Name)
            ):
                names[target.id] = made()

    for node in nodes:
        if isinstance(node, ast.Attribute):
            lookup(node)
        elif isinstance(node, ast.Call):
            function = lookup(node.func)
            accepted = accepted_arguments(function) if function is not None else None
            if accepted is None:
                continue
            problems += [
                f"{ast.unparse(node.func)} does not take {keyword.arg}"
                for keyword in node.keywords
                if keyword.arg and keyword.arg not in accepted
            ]
    return list(dict.fromkeys(problems))


def plot_parser(monkeypatch):
    """Return the argument parser of ``exosim-plot``, without running a plot."""

    class FoundError(Exception):
        """Stops the command as soon as its parser is ready."""

    def stop(parser, *args, **kwargs):
        raise FoundError(parser)

    with monkeypatch.context() as patch:
        patch.setattr(argparse.ArgumentParser, "parse_args", stop)
        with pytest.raises(FoundError) as found:
            plotter.main()
    return found.value.args[0]


def command_problem(line, parser):
    """
    Return why a command line of ExoSim is wrong, None if its options exist.

    ``parser`` is the parser of ``exosim-plot``. The values are not checked,
    because the docs use placeholders for them.
    """
    program, *arguments = shlex.split(line, comments=True)
    if program == "exosim-plot":
        try:
            parser.parse_args(arguments)
        except SystemExit as stop:
            return None if stop.code == 0 else "wrong arguments"
        return None
    if program == "exosim":
        if not arguments or arguments[0].startswith("-"):
            return None
        name = arguments.pop(0)
        command = cli_module.cli.commands.get(name)
        if command is None:
            return f"no command {name}"
    else:
        command = COMMANDS.get(program)
        if command is None:
            return None
    try:
        command.make_parser(click.Context(command)).parse_args(arguments)
    except click.UsageError as error:
        return error.format_message()
    return None


def commands(text):
    """Return the lines of a page that run ExoSim, joined where they continue."""
    joined = re.sub(r"\s*\\\n\s*", " ", text)
    return [
        line.strip().removeprefix("$ ")
        for line in joined.splitlines()
        if re.match(r"\s+(\$ )?exosim(-[a-z-]+)? +\S", line) and "`" not in line
    ]


def keywords(text):
    """Return the XML keywords used in the XML examples of a page."""
    blocks = "\n".join(code for _, code in code_blocks(text, "xml"))
    return set(re.findall(r"<([A-Za-z_]\w*)", blocks))


def missing_paths(text, repo=REPO):
    """
    Return the paths of the repository named in a page that do not exist.

    The release tools in ``scripts`` are not in the public repository nor in the
    source package, so their paths are checked only where that folder exists.
    """
    names = re.findall(r"``((?:src|tests|examples?|scripts|docs)/[\w./-]*\w)/?``", text)
    return [
        name
        for name in names
        if name not in GENERATED_FILES
        and not (repo / name).exists()
        and not (name.startswith("scripts/") and not (repo / "scripts").is_dir())
    ]


@pytest.fixture(scope="module")
def known_words():
    """All the words in the code and in the example configurations."""
    files = [
        *(REPO / "src" / "exosim").rglob("*.py"),
        *(REPO / "examples").rglob("*.xml"),
    ]
    words = set()
    for path in files:
        words.update(re.findall(r"\w+", path.read_text(encoding="utf-8")))
    return words


def report(problems):
    """Join the problems of all the pages in a readable message."""
    return "\n" + "\n".join(problems)


def test_cross_references_exist():
    problems = [
        f"{page}: {problem}"
        for page, text in pages().items()
        for problem in reference_problems(text)
    ]
    assert not problems, report(problems)


def test_cross_references_in_the_docstrings_exist():
    problems = [
        f"{path.relative_to(REPO)}: {problem}"
        for path in sorted((REPO / "src" / "exosim").rglob("*.py"))
        for problem in reference_problems(path.read_text(encoding="utf-8"))
    ]
    assert not problems, report(problems)


def test_python_examples_match_the_code():
    problems = [
        f"{page}:{line}: {problem}"
        for page, text in pages().items()
        for line, code in code_blocks(text, "python")
        for problem in python_problems(code)
    ]
    assert not problems, report(problems)


def test_commands_use_existing_options(monkeypatch, capsys):
    parser = plot_parser(monkeypatch)
    found = [(page, line) for page, text in pages().items() for line in commands(text)]
    assert found
    problems = [
        f"{page}: {line}: {problem}"
        for page, line in found
        if (problem := command_problem(line, parser))
    ]
    assert not problems, report(problems)


def test_xml_keywords_are_used(known_words):
    problems = [
        f"{page}: <{keyword}>"
        for page, text in pages().items()
        for keyword in sorted(keywords(text) - known_words - INVENTED_KEYWORDS)
    ]
    assert not problems, report(problems)


def test_repository_paths_exist():
    problems = [
        f"{page}: {name}"
        for page, text in pages().items()
        for name in missing_paths(text)
    ]
    assert not problems, report(problems)


# The checks above pass on a correct page, so here they get wrong ones.


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("from exosim.models import Channel", "cannot import exosim.models.Channel"),
        (
            "import exosim.tasks.load as load\nclass A(load.LoadResponsivity): pass",
            "load.LoadResponsivity does not exist",
        ),
        (
            "from exosim.tasks.subexposures import ComputeReadingScheme\n"
            "task = ComputeReadingScheme()\n"
            "task(parameters=p, focal_plane=f)",
            "task does not take focal_plane",
        ),
        ("a = = 1", "syntax error"),
    ],
)
def test_python_problems_finds_wrong_examples(code, expected):
    (problem,) = python_problems(code)
    assert expected in problem


@pytest.mark.parametrize(
    "code",
    [
        "from exosim.models.channel import Channel\nChannel(parameters=p, time=t)",
        "import exosim.tasks.instrument as i\nclass A(i.LoadResponsivity): pass",
        "import numpy as np\nnp.not_checked(here=1)",
    ],
)
def test_python_problems_accepts_right_examples(code):
    assert python_problems(code) == []


def test_reference_problems():
    page = (
        ":class:`~exosim.models.channel.Channel` "
        ":func:`text <exosim.models.channel.missing>` "
        ":attr:`~exosim.models.signal.Signal.data`"
    )
    assert reference_problems(page) == [":func: exosim.models.channel.missing"]


@pytest.mark.parametrize(
    ("line", "right"),
    [
        ("exosim-ndrs -c a.xml -i a.h5 -o b.h5 --chunk-size N", True),
        ("exosim-ndrs -c a.xml -i a.h5 -o b.h5 --chunk_size N", False),
        ("exosim focalplane -c a.xml -o b.h5", True),
        ("exosim missing -c a.xml", False),
        ("exosim-plot -i a.h5 -o plots/ --ndrs", True),
        ("exosim-plot -i a.h5 -o plots/ -ndrs", False),
    ],
)
def test_command_problem(line, right, monkeypatch, capsys):
    assert (command_problem(line, plot_parser(monkeypatch)) is None) is right


def test_code_blocks_commands_and_keywords():
    page = textwrap.dedent(
        """
        Text with <not_a_keyword>.

        .. code-block:: xml
            :linenos:

            <channel> name
                <old_name unit="s"> 1 </old_name>
            </channel>

        .. code-block:: console

            $ exosim-ndrs -c a.xml \\
                -o b.h5

        The end.
        """
    )
    ((line, code),) = code_blocks(page, "xml")
    assert line == 4
    assert code.strip().startswith("<channel>")
    assert "The end" not in code
    assert keywords(page) == {"channel", "old_name"}
    assert commands(page) == ["exosim-ndrs -c a.xml -o b.h5"]


def test_missing_paths(tmp_path):
    (tmp_path / "examples").mkdir()
    page = (
        "``examples/`` ``examples/data`` ``example/data`` ``scripts/release.py`` "
        "``src/exosim/_version.py``"
    )
    # a copy without the release tools, as the public repository
    assert missing_paths(page, tmp_path) == ["examples/data", "example/data"]
    (tmp_path / "scripts").mkdir()
    assert "scripts/release.py" in missing_paths(page, tmp_path)
