"""Callbacks can launch Entries before reading module data on the host."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

REENTRY = RESIDENT / "reentry"


@pytest.mark.cuda
def test_pointer_callback_reads_latest_increment(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (REENTRY / "callback.f90",),
        {"main": REENTRY / "main.f90"},
        ("work::step", "work::advance"),
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=2)
    assert output == "3\n3\n6\n6\n"


def test_forwarded_callback_keeps_target_and_uncertainty(tmp_path):
    source = (
        (REENTRY / "callback.f90")
        .read_text()
        .replace(
            "  subroutine step(k)",
            dedent("""\
            subroutine relay(g)
              procedure(touch) :: g
              call apply(g)
            end subroutine
            subroutine step(k)
            """),
        )
        .replace("call apply(touch)", "call relay(touch)")
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step", "work::advance")
    )
    assert "work::touch" in report["followed"]
    (call,) = [item for item in report["audit"] if item["text"] == "CALL f"]
    assert call["calls"] == ["$unresolved", "work::touch"]
    assert call["access"] == "leave"


@pytest.mark.parametrize(
    "declaration",
    [
        "integer, external :: g",
        "procedure(touch) :: g",
        dedent("""\
            interface
              integer function g()
              end function
            end interface"""),
    ],
    ids=["external", "procedure", "interface"],
)
def test_function_callback_guards_unseen_caller(tmp_path, declaration):
    source = dedent(f"""\
        module work
          implicit none
          integer, allocatable :: a(:)
        contains
          subroutine advance()
            integer i
            do i = 1, size(a)
              a(i) = a(i) + 1
            end do
          end subroutine
          integer function touch()
            touch = a(1)
          end function
          integer function other()
            call advance()
            other = a(1)
          end function
          subroutine apply(g)
            {declaration}
            integer k
            k = g()
            print *, k
          end subroutine
          subroutine step()
            call advance()
            call apply(touch)
          end subroutine
        end module
        """)
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step", "work::advance")
    )
    (call,) = [item for item in report["audit"] if item["text"] == "k = g()"]
    assert call["calls"] == ["$unresolved", "work::touch"]
    assert call["access"] == "leave"
