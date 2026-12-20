"""
A routine's temporary arrays get storage the domain lends, instead of an
allocation in every call.
"""

from textwrap import dedent

import pytest
from fparser.two.Fortran2003 import Allocate_Stmt, Deallocate_Stmt
from fparser.two.utils import walk

from compiler.frontend.syntax import parse_fortran
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.scopes.resident_temporaries import _are_paired
from compiler.tests.resident_application_support import require_fortran
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "temporaries/smooth.f90"


def write_smooth(directory, use, more=""):
    """Add a use of old or a second array to smooth in a private copy."""
    text = SOURCE.read_text()
    if more:
        text = (
            text.replace("old(:,:,:)", "old(:,:,:)" + more)
            .replace(
                "allocate(old(0:n+1, n, n))",
                "allocate(old(0:n+1, n, n), line(n))",
            )
            .replace("deallocate(old)", "deallocate(old, line)")
        )
    if use:
        before = text.index("deallocate(old)")
        text = text[:before].rstrip() + f"\n{use}\n" + text[before:]
    path = directory / SOURCE.name
    path.write_text(text)
    return path


def prepare_source(tmp_path, *, use=""):
    """
    Prepare smooth with an optional host statement before DEALLOCATE.

    Return what `prepare` returns, with `smooth::twice` selected, and the
    prepared text of the module.
    """
    tmp_path.mkdir(exist_ok=True)
    source = write_smooth(tmp_path, use) if use else SOURCE
    result = prepare(
        ResidentProject((source,), Selection(("smooth::twice",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    return result, (tmp_path / "prepared/sources/smooth.f90").read_text()


def test_array_allocated_and_deallocated_in_each_call_is_lent_by_domain(
    tmp_path,
):
    result, text = prepare_source(tmp_path)
    assert result["temporaries"] == [
        {"procedure": "smooth::twice", "name": "old"}
    ]

    # A pointer takes what the domain lends; the two statements ask the domain.
    assert "REAL(KIND = 8), POINTER, CONTIGUOUS :: old(:, :, :)" in text
    assert "allocate(old" not in text
    work = text[text.index("call resident%work(") :]
    assert "[integer :: 0, 1, 1], &\n" in work
    assert "[integer :: n + 1, n, n], old)" in work
    assert work.index("call resident_require(fort_device_run(") < work.index(
        "call resident%work_done(old)"
    )

    # Neither statement is host code that needs the array handed over or
    # released.
    assert result["audit"] == []
    assert "resident%release(" not in text


@pytest.mark.parametrize(
    ("argument", "lent"), [("old", True), ("x=old", False)]
)
def test_only_positional_call_allows_lent_storage(tmp_path, argument, lent):
    source = write_smooth(tmp_path, f"call consume({argument})")
    helper = dedent("""\
        subroutine consume(x)
        real(8), intent(in) :: x(:,:,:)
        end subroutine
        end module
        """)
    source.write_text(source.read_text().replace("end module", helper))
    result = prepare(
        ResidentProject((source,), Selection(("smooth::twice",))),
        tmp_path / "prepared",
        fortran=require_fortran(),
    )
    assert [item["name"] for item in result["temporaries"]] == (
        ["old"] if lent else []
    )


def test_host_code_that_reads_lent_array_asks_whether_pointer_is_there(
    tmp_path,
):
    result, text = prepare_source(tmp_path, use="n = n + 0 * int(old(1,1,1))")
    assert result["temporaries"] == [
        {"procedure": "smooth::twice", "name": "old"}
    ]
    assert [
        (finding["text"], finding["access"]) for finding in result["audit"]
    ] == [("n = n + 0 * INT(old(1, 1, 1))", "arrays")]

    # The statement takes the array from the device where it is there: of a
    # pointer, that is ASSOCIATED.
    access = text[
        text.index("fort_host = resident%active") : text.index(
            "n = n + 0 * int(old(1,1,1))"
        )
    ]
    assert "= associated(old)\n" in access
    assert "allocated(old)" not in text


def test_array_used_in_way_pointer_would_change_stays_allocation(
    tmp_path,
):
    for number, (use, more) in enumerate(
        (
            # Whether it is allocated is asked, the whole array is written out,
            # it is handed to unknown code.
            ("if (allocated(old)) n = n", ""),
            ("print *, old", ""),
            ("call other(old)", ""),
            # Another array shares its statement and is no temporary of this
            # kind.
            ("", ", line(:)"),
        )
    ):
        directory = tmp_path / str(number)
        directory.mkdir()
        path = write_smooth(directory, use, more)
        result = prepare(
            ResidentProject((path,), Selection(("smooth::twice",))),
            directory / "prepared",
            fortran=require_fortran(),
        )
        assert result["temporaries"] == [], use or more
        assert (
            "allocate(old"
            in (directory / "prepared/sources/smooth.f90").read_text()
        )


def test_each_allocation_needs_its_deallocation_among_same_statements():
    def are_paired(body):
        tree = parse_fortran(f"""\
subroutine s(n)
integer :: n, i
real, allocatable :: a(:,:,:)
{body}end subroutine
""")
        return _are_paired(
            walk(tree, Allocate_Stmt), walk(tree, Deallocate_Stmt)
        )

    pair = dedent("""\
        allocate(a(n,n,n))
        a = 0
        deallocate(a)
        """)

    # One pair, a pair in each branch, and a pair in each run of a loop.
    assert are_paired(pair)
    assert are_paired(f"""\
if (n > 1) then
{pair}else
{pair}end if
""")
    assert are_paired(f"""\
do i = 1, n
{pair}end do
""")

    # A loop inside the pair may be left; the pair itself may not, nor may its
    # halves stand in two branches.
    assert are_paired(
        dedent("""\
            allocate(a(n,n,n))
            do i = 1, n
            if (i > 2) exit
            end do
            deallocate(a)
            """)
    )
    assert not are_paired(
        dedent("""\
            do i = 1, n
            allocate(a(n,n,n))
            if (i > 2) exit
            deallocate(a)
            end do
            """)
    )
    assert not are_paired(
        dedent("""\
            if (n > 1) then
            allocate(a(n,n,n))
            else
            deallocate(a)
            end if
            """)
    )
    assert not are_paired(
        dedent("""\
            allocate(a(n,n,n))
            if (n > 1) then
            deallocate(a)
            end if
            """)
    )
    assert not are_paired(
        dedent("""\
            allocate(a(n,n,n))
            allocate(a(n,n,n))
            deallocate(a)
            """)
    )
    assert not are_paired("allocate(a(n,n,n))\n")


def test_arrays_that_share_statements_through_others_are_lent_together_or_not_at_all(
    tmp_path,
):
    from compiler.frontend.source_effects import SourceEffects
    from compiler.scopes.resident_temporaries import _list_temporaries

    # a shares its ALLOCATE with b, b its DEALLOCATE with c, and c is written
    # out whole: none is lent.
    source = tmp_path / "chain.f90"
    source.write_text(
        dedent("""\
            module chain
            integer :: n
            contains
            subroutine work()
            real(8), allocatable :: a(:,:,:), b(:,:,:), c(:,:,:)
            allocate(a(n, n, n), b(n, n, n))
            allocate(c(n, n, n))
            a(1, 1, 1) = 0
            b(1, 1, 1) = 0
            c = 0
            print *, c
            deallocate(a)
            deallocate(b, c)
            end subroutine
            end module
            """)
    )
    analysis = SourceEffects([source])
    assert (
        _list_temporaries(
            analysis, analysis.routines["chain::work"], "chain::work"
        )
        == []
    )
