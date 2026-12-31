"""Programs of several tests that share one CUDA build."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    GroupedProgram,
    build_grouped,
    require_fortran,
)


class RecordingBuilder(NamedTuple):
    """
    Stands in for the build with CUDA. As a compiler would, it refuses a set
    of sources with a fault among them.
    """

    cache: Path
    built: list[list[str]]

    def get_fortran(self) -> str:
        return require_fortran()

    def __call__(self, prepared, directory, *, programs, **options):
        return self.build([prepared], directory, programs)

    def build_parts(self, parts, directory, *, name):
        prepared = [part.prepared for part in parts.values()]
        return self.build(prepared, directory, parts)

    def build(self, preparations, directory, programs):
        self.built.append(sorted(programs))
        for prepared in preparations:
            for row in prepared["sources"]:
                if "fault" in Path(row["original"]).read_text():
                    raise RuntimeError(f"compile failed: {row['original']}")
        return {name: directory / name for name in programs}


def write_program(number: int, statement: str) -> GroupedProgram:
    """Write a program with a module of its own."""
    return GroupedProgram(
        {
            f"m{number}.f90": dedent(f"""\
                module m{number}
                contains
                subroutine fill(a)
                real, intent(inout) :: a(:)
                integer :: i
                do i = 1, size(a)
                  a(i) = {number}
                end do
                end subroutine
                end module
                """)
        },
        dedent(f"""\
            program p{number}
            use m{number}
            real :: a(4)
            call fill(a)
            {statement}
            end program
            """),
        (f"m{number}::fill",),
    )


@pytest.fixture(name="builder")
def record_builds(tmp_path: Path) -> RecordingBuilder:
    return RecordingBuilder(tmp_path / "cache", [])


@pytest.mark.parametrize(
    ("joint", "entries"), [(True, 3), (False, 1)], ids=["joint", "apart"]
)
def test_programs_of_group_share_one_build(
    builder: RecordingBuilder, joint: bool, entries: int
):
    programs = {f"p{n}": write_program(n, "print *, a") for n in (1, 2, 3)}
    for name in programs:
        project, binaries = build_grouped(
            builder, "group", programs, name, joint=joint
        )
        assert binaries[name].name == name
        assert len(project["entries"]) == entries
    assert builder.built == [["p1", "p2", "p3"]]


@pytest.mark.parametrize("joint", [True, False], ids=["joint", "apart"])
def test_only_program_at_fault_fails(builder: RecordingBuilder, joint: bool):
    programs = {
        f"p{n}": write_program(n, statement)
        for n, statement in ((1, "print *, a"), (2, "fault = 1"), (3, "stop"))
    }
    for name in ("p1", "p3", "p1"):
        _, binaries = build_grouped(
            builder, "group", programs, name, joint=joint
        )
        assert list(binaries) == [name]

    for _ in range(2):
        with pytest.raises(RuntimeError, match=r"compile failed: .*p2\.f90"):
            build_grouped(builder, "group", programs, "p2", joint=joint)

    # The group once, and then each program once.
    assert builder.built == [["p1", "p2", "p3"], ["p1"], ["p3"], ["p2"]]
