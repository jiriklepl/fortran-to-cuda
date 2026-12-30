"""
The domain forgets a routine's own array before its storage ends.

Otherwise queued work would read freed storage, or write old values into the
array that stands there next.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.resident.yields import collect_statements
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

SOURCES = RESIDENT / "local_arrays"


class Ending(NamedTuple):
    """A routine of `arrays.f90` and where its array `v` ends."""

    routine: str

    # The statement that a release of `v` precedes, None without one.
    released_before: str | None

    # The kernels that a call launches.
    launches: int = 1


ENDINGS = [
    Ending("end_allocatable", "end subroutine", launches=2),
    Ending("end_assigned", "end subroutine"),
    Ending("end_automatic", "end subroutine"),
    Ending("end_fixed", "contains"),
    Ending("end_block", "end block"),
    Ending("end_exit", "exit"),
    Ending("end_unless_error", "end block", launches=2),
    Ending("end_object", "end subroutine"),
    Ending("return_early", "return"),
    Ending("return_in_branch", "return"),
    #
    # The condition reads the array first.
    Ending("return_after_read", "end subroutine"),
    #
    Ending("free_array", "deallocate"),
    #
    # Storage that outlasts the call, or that the domain lends.
    Ending("keep_saved", None, launches=2),
    Ending("free_paired", None, launches=2),
]


# All but `hand_on`.
ROUTINES = (
    *("arrays::divide", "arrays::double", "arrays::copy", "arrays::end_*"),
    *("arrays::return_*", "arrays::keep_*", "arrays::free_*"),
)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    return prepare_sources(
        tmp_path_factory.mktemp("arrays"),
        [SOURCES / "arrays.f90", SOURCES / "main.f90"],
        ROUTINES,
    )


@pytest.fixture(scope="module")
def resident_text(prepared):
    return prepared.select_source("arrays.f90")[1]


@pytest.mark.parametrize("row", ENDINGS, ids=lambda row: row.routine)
def test_domain_forgets_array_before_its_storage_ends(resident_text, row):
    routine = read_routine_text(resident_text, row.routine)
    name = "b%v" if row.routine == "end_object" else "v"
    _, release, after = routine.partition(f"call resident%release({name})\n")
    if row.released_before is None:
        assert not release
        return

    # END BLOCK closes the access, unless the access holds the statement.
    following = after.lower().splitlines()[:2]
    assert any(
        line.strip().startswith(row.released_before) for line in following
    )


def test_release_takes_no_arrays_from_device(prepared):
    releases = [
        finding
        for finding in prepared.project["audit"]
        if finding["access"] == "release"
    ]
    assert {finding["text"] for finding in releases} == {
        *("CONTAINS", "DEALLOCATE(other)", "DEALLOCATE(v)", "END BLOCK"),
        *("END SUBROUTINE", "EXIT", "IF (early) RETURN", "RETURN"),
    }
    assert collect_statements(releases) == {}


def test_epoch_ends_before_host_routine_hands_on_its_own_array(prepared):
    assert {
        (finding["access"], finding["text"])
        for finding in prepared.project["audit"]
        if finding["access"] == "leave"
    } == {("leave", "CALL hand_on(p, w)")}


def test_argument_of_entry_statement_is_not_released(tmp_path):
    # No argument stands for `v` in a call of `first`.
    source = dedent("""\
        module steps
        contains
          subroutine first(p)
            real(8), intent(inout) :: p(:)
            real(8), intent(inout) :: v(:)
            p = 2 * p
            return
          entry second(v)
            call double(v)
          end subroutine
          subroutine double(v)
            real(8), intent(inout) :: v(:)
            integer :: i
            do i = 1, size(v)
              v(i) = 2 * v(i)
            end do
          end subroutine
        end module
        """)
    _, texts = prepare_sources(tmp_path, {"m.f90": source}, ("steps::*",))
    assert "resident%release" not in texts["m.f90"]
