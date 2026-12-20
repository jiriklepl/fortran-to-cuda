"""
What an entry is given for MIN and MAX of more than two operands rests on how
the native compiler takes them.
"""

import subprocess

import pytest

from compiler.tests.resident_application_support import require_fortran
from compiler.tests.source_paths import NATIVE

# Every combination of zero of either sign, finite values, NaN and the
# infinities.
PROGRAM = NATIVE / "min_max.f90"


@pytest.mark.parametrize(
    "options", [["-O0"], ["-O3"], ["-O3", "-ffp-contract=off", "-fopenmp"]]
)
def test_native_compiler_takes_operands_of_min_and_max_one_after_another(
    tmp_path, options
):
    subprocess.run(
        [
            require_fortran(),
            *options,
            "-ffree-line-length-none",
            str(PROGRAM),
            "-o",
            "fold",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        ["./fold"], cwd=tmp_path, check=True, capture_output=True, text=True
    )

    # MIN(a, b, c) has the bits of MIN(MIN(a, b), c), which is the form an entry
    # computes.
    assert result.stdout.split() == ["differing", "0"]
