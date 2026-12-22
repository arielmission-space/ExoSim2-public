"""The Python processes started by the tests load the code under test."""

import subprocess
import sys

import exosim


def test_child_process_loads_the_same_exosim(tmp_path):
    # from another folder, so that the child cannot find it by chance
    out = subprocess.run(
        [sys.executable, "-c", "import exosim; print(exosim.__file__)"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == exosim.__file__
