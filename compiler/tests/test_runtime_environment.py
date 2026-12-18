"""
Values of the environment variables that the runtime reads, over its reference
backend, which needs no GPU.
"""

# ruff: noqa: F811 - imported pytest fixture.
from __future__ import annotations

from typing import NamedTuple

import pytest

from compiler.tests.test_resident_domain_reference import (  # noqa: F401
    compile_program,
    reference_domain,
    run_executable,
)

pytestmark = pytest.mark.native


class Variable(NamedTuple):
    """An environment variable, with values it takes and does not take."""

    name: str

    # What the message says after the name.
    rule: str

    taken: list[str]

    # Values that only this variable refuses, such as numbers out of its range.
    refused: list[str]


# No variable takes these: an empty value, blanks or text around the number,
# and a sign.
NEVER_TAKEN = ["", " ", " 1", "1 ", "1 1", "1x", "x1", "eight", "+1", "-1"]

VARIABLES = [
    Variable(
        "FORT_RESIDENT_HOST_THREADS",
        "must be a positive integer up to 2147483647",
        taken=["1", "2147483647"],
        # The last one is longer than the 16 characters that the domain reads.
        refused=["0", "2147483648", "00000000000000001"],
    ),
    Variable(
        "FORT_RESIDENT_WORK_SHAPES",
        "must be a positive integer up to 2147483647",
        taken=["1", "2147483647"],
        refused=["0", "2147483648", "00000000000000001"],
    ),
]


# Without a budget of its own, the epoch reads all the variables.
PROGRAM = """\
program epoch
  use iso_c_binding
  use fort_resident_domain
  implicit none
  type(resident_domain) :: owner
  call owner%begin_epoch(0_c_int)
  print '(i0)', owner%unclaimed()
  call owner%close()
end program
"""


@pytest.fixture(scope="module")
def epoch_program(reference_domain, tmp_path_factory):
    directory = tmp_path_factory.mktemp("epoch_program")
    return compile_program(reference_domain, directory, PROGRAM)


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        pytest.param(variable, value, id=f"{variable.name}={value}")
        for variable in VARIABLES
        for value in NEVER_TAKEN + variable.refused
    ],
)
def test_value_not_taken_stops_run_with_message(epoch_program, variable, value):
    result = run_executable(epoch_program, **{variable.name: value})
    assert result.returncode != 0
    assert f"{variable.name} {variable.rule}" in result.stderr


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        pytest.param(variable, value, id=f"{variable.name}={value}")
        for variable in VARIABLES
        for value in variable.taken
    ],
)
def test_value_taken_runs(epoch_program, variable, value):
    result = run_executable(epoch_program, **{variable.name: value})
    assert result.returncode == 0, result.stderr
