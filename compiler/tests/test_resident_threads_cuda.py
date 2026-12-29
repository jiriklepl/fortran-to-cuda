"""
OpenMP threads that call a selected routine, at run time: they get the values
of the native program while other routines keep the arrays on the device.
"""

import re
from pathlib import Path
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    ProgramGroup,
    Run,
    count_launches,
    run_program,
)
from compiler.tests.source_paths import RESIDENT
from compiler.tests.test_resident_threads import (
    COLUMNS,
    CONSTRUCTS,
    MAIN,
    PLAIN,
    SHARED,
    TEAMS,
    WORK,
    write_sweep,
)

pytestmark = pytest.mark.cuda

THREADS = 8

# Main programs sweep 400 columns three times.
SWEEPS = 3 * 400


class ThreadCase(NamedTuple):
    """An application of the group, with modules of its own."""

    modules: str

    # Without the suffix that tells its modules from those of other cases.
    routines: tuple[str, ...] = ("columns::column",)

    launches: int = 0

    main: str = MAIN.read_text()


BOTH = ("columns::column", "sweeps::sweep")

CASES = {
    **{
        name.replace(" ", "_"): ThreadCase(COLUMNS + write_sweep(construct))
        for name, construct in CONSTRUCTS.items()
        if name != "serial"
    },
    "plain": ThreadCase(PLAIN + write_sweep(CONSTRUCTS["parallel do"])),
    "shared": ThreadCase(SHARED + write_sweep(TEAMS)),
    "serial": ThreadCase(
        COLUMNS + write_sweep(CONSTRUCTS["serial"]), launches=SWEEPS
    ),
    "both": ThreadCase(
        COLUMNS + write_sweep(CONSTRUCTS["parallel do"]), BOTH, SWEEPS
    ),
    "both_shared": ThreadCase(SHARED + write_sweep(TEAMS), BOTH, SWEEPS),
    # The loop of `driver` launches once for each column.
    "followed": ThreadCase(
        PLAIN + WORK.read_text(),
        ("work::driver",),
        400,
        (RESIDENT / "threads/working.f90").read_text(),
    ),
    "beside_entry": ThreadCase(
        COLUMNS + WORK.read_text(),
        ("work::driver", "columns::column"),
        400,
        (RESIDENT / "threads/working.f90").read_text(),
    ),
}


def name_modules(text: str, case: str) -> str:
    """Give the modules of a case names of its own."""
    return re.sub(r"\b(columns|sweeps|work)\b", rf"\1_{case}", text)


def write_program(case: ThreadCase, name: str, *, epoch: bool) -> str:
    """Write the main program of a case, named after it."""
    text = re.sub(r"(?m)^program \w+$", f"program {name}", case.main, count=1)
    return text if epoch else text.replace("!$fort", "!")


def write_group(cases: dict[str, ThreadCase]) -> ProgramGroup:
    """Put cases into one build: each runs in an epoch and without one."""
    return ProgramGroup(
        "".join(
            name_modules(case.modules, name) for name, case in cases.items()
        ),
        tuple(
            name_modules(routine, name)
            for name, case in cases.items()
            for routine in case.routines
        ),
        {
            program: name_modules(
                write_program(case, program, epoch=epoch), name
            )
            for name, case in cases.items()
            for program, epoch in (
                (f"epoch_{name}", True),
                (f"outside_{name}", False),
            )
        },
    )


@pytest.fixture(scope="module")
def threaded(resident_builder):
    return write_group(CASES).build(resident_builder, "threads").binaries


def run_threads(binary: Path, threads: int = THREADS, **variables) -> Run:
    """Run a program whose waiting threads leave the CPU to others."""
    return run_program(
        binary, threads=threads, OMP_WAIT_POLICY="passive", **variables
    )


def check_runs(binaries, name: str, launches: int, runs: int = 1) -> None:
    """Compare a program with its native twin."""
    native = run_threads(binaries[name + "-native"])
    assert native.output == "0\n"
    for _ in range(runs):
        device = run_threads(binaries[name], FORT_RUNTIME_TRACE="1")
        assert device.output == native.output
        assert count_launches(device.trace) == launches


@pytest.mark.parametrize("name", CASES)
def test_threads_compute_values_of_native_program(threaded, name):
    launches = CASES[name].launches

    # Threads that share an array do not show it in every run.
    runs = 1 if launches else 3
    check_runs(threaded, f"epoch_{name}", launches, runs)
    check_runs(threaded, f"outside_{name}", 0, runs)
