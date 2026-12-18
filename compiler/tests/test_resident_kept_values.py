"""
A sum that only loop nests use stays on the device, as the one element of an
array the procedure keeps.
"""

from textwrap import dedent

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.resident.reductions import lower_reductions
from compiler.tests.resident_kept_values_support import KEPT, MAIN


def test_a_sum_that_nests_use_is_folded_changed_and_asked_on_the_device():
    text, records = lower_reductions(KEPT, ["kept::fix"])
    assert [
        (record.get("variables"), record.get("kept"), record.get("nests"))
        for record in records
    ] == [(["mean"], ["mean"], 4)]
    fix = text[text.index("subroutine fix") : text.index("end subroutine")]

    # The variable is the one element of an array that the procedure keeps.
    assert "REAL(KIND = 8), save, target :: fort_kept1(1)\n" in fix
    assert "real(8) :: mean" not in fix
    assert "mean" not in fix.replace("!$fort reduction(+: mean)", "")

    # The final values are folded into it by a nest, in the host's order, and
    # nothing is asked for.
    assert (
        dedent("""\
            do fort_red1_one = 1, 1
                do fort_red1_slot = 1, fort_red1_last
                  fort_kept1(fort_red1_one) = fort_kept1(fort_red1_one) + fort_red1_q1(fort_red1_slot)
            """)
        in fix
    )
    assert "!$fort observe" not in fix

    # An assignment from scalars is a loop of one iteration.
    for statement in (
        "fort_kept1(fort_kept1_one) = 0",
        "fort_kept1(fort_kept1_one) = fort_kept1(fort_kept1_one) / (nx*ny*nz)",
        "fort_kept1(fort_kept1_one) = fort_kept1(fort_kept1_one) - ref%value",
    ):
        assert (
            dedent(f"""\
                do fort_kept1_one = 1, 1
                  {statement}
                end do
                """)
            in fix
        )

    # Host code that needs the value names an array.
    assert "ref%value = fort_kept1(1)\n" in fix

    # The condition on the value goes into the nest it guards.
    assert "if (fort_kept1(1) /= 0) then\ndo k" not in fix
    assert (
        dedent("""\
            do i = 1, nx
              if (fort_kept1(1) /= 0) then
            pr(i,j,k) = pr(i,j,k) - fort_kept1(1)
              end if
            end do
            """)
        in fix
    )

    # The original nest runs where the rewritten ones do not, as host code that
    # the audit gives its access.
    assert (
        dedent("""\
            do k = 1, nz
              ! fort_red1_original
            do j = 1, ny
            do i = 1, nx
            fort_kept1(1) = fort_kept1(1) + pr(i,j,k)
            """)
        in fix
    )


def test_a_value_stays_a_variable_where_keeping_it_would_not_be_the_same_or_would_not_pay():
    def list_kept_values(source):
        return [
            record.get("kept")
            for record in lower_reductions(source, ["kept::fix"])[1]
        ]

    assert list_kept_values(KEPT) == [["mean"]]

    # No nest reads it: the host is who needs it.
    assert list_kept_values(
        KEPT.replace(
            "pr(i,j,k) = pr(i,j,k) - mean", "pr(i,j,k) = pr(i,j,k) - ref%value"
        )
    ) == [None]

    # A dummy, a variable with a first value, and one that a loop counts with
    # are not the procedure's plain own.
    assert list_kept_values(
        KEPT.replace(
            "subroutine fix(pr, set_value)",
            "subroutine fix(pr, set_value, mean)",
        )
    ) == [None]
    assert list_kept_values(
        KEPT.replace("real(8) :: mean\n", "real(8) :: mean = 0\n")
    ) == [None]
    assert list_kept_values(
        KEPT.replace(
            "real(8) :: mean\n",
            dedent("""\
                real(8) :: mean
                save :: mean
                """),
        )
    ) == [None]

    # A condition that also asks the host's values stays the host's.
    text = lower_reductions(
        KEPT.replace(
            "if (mean /= 0) then", "if (mean /= 0 .and. ref%kind > 0) then"
        ),
        ["kept::fix"],
    )[0]
    assert (
        dedent("""\
            if (fort_kept1(1) /= 0 .and. ref%kind > 0) then
            do k = 1, nz
            """)
        in text
    )

    # A loop variable that is named after the construct keeps the construct: the
    # loops would leave it changed.
    text = lower_reductions(
        KEPT.replace(
            dedent("""\
                end if
                end subroutine
                subroutine grow"""),
            dedent("""\
                end if
                ref%kind = k
                end subroutine
                subroutine grow"""),
        ),
        ["kept::fix"],
    )[0]
    assert (
        dedent("""\
            if (fort_kept1(1) /= 0) then
            do k = 1, nz
            """)
        in text
    )


def test_the_nests_of_a_kept_value_are_entries_and_the_host_asks_only_where_it_names_it(
    tmp_path,
):
    module, source = tmp_path / "kept.f90", tmp_path / "keeping.f90"
    module.write_text(KEPT)
    source.write_text(MAIN)
    prepared = prepare(
        ResidentProject(
            (module, source), Selection(("kept::fix", "kept::grow"))
        ),
        tmp_path / "prepared",
        fortran="gfortran",
    )
    assert not prepared["selection"]["rejected"]
    assert [
        (record["kept"], record["compiled"])
        for record in prepared["reductions"]
    ] == [(["mean"], True)]
    text = (tmp_path / "prepared/sources/kept.f90").read_text()
    fix = text[text.index("subroutine fix") : text.index("end subroutine")]

    # Where the rewritten nests run, one host statement asks for the value: the
    # one that stores it.
    # The other questions stand where an entry does not run its statements.
    fallback = fix.index("! fort_red1_original")
    stored = fix.index("ref%value = fort_kept1(1)")
    asked = fix.rindex("call resident%observe(", 0, stored)
    assert (
        fallback
        < asked
        < fix.index("resident%held(fort_kept1)])", asked)
        < stored
    )

    # Where they do not, the original nest asks for the field it reads and takes
    # the value it changes.
    assert fix.rindex("resident%held(pr)])", 0, fallback) < fix.rindex(
        "call resident%host_takes([", 0, fallback
    )
    assert "host_modify" not in fix


def _find_all(text: str, part: str) -> list[int]:
    """Find every position where ``part`` begins in ``text``."""
    found, start = [], text.find(part)
    while start >= 0:
        found.append(start)
        start = text.find(part, start + 1)
    return found
