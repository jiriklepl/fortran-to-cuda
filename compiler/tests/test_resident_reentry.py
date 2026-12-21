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
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("callback.f90", "3\n3\n6\n6\n"),
        ("external.f90", "1\n2\n2\n3\n4\n4\n"),
    ],
)
def test_pointer_callback_reads_latest_increment(
    tmp_path, resident_builder, source, expected
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (REENTRY / source,),
        {"main": REENTRY / "main.f90"},
        ("work::step", "work::advance"),
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=2)
    assert output == expected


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
    check_dispatch(tmp_path, source, "CALL f")


def check_dispatch(tmp_path, source, statement):
    """Keep the supplied callback visible and guard unknown targets."""
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step", "work::advance")
    )
    assert "work::touch" in report["followed"]
    (call,) = [item for item in report["audit"] if item["text"] == statement]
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
    check_dispatch(tmp_path, source, "k = g()")


def test_external_function_can_reenter_before_read(tmp_path):
    report, _ = prepare_sources(
        tmp_path, (REENTRY / "external.f90",), ("work::step", "work::advance")
    )
    assert any(
        item["text"] == "CALL p(other)" and item["access"] == "leave"
        for item in report["audit"]
    )


@pytest.mark.parametrize("direct", [True, False], ids=["direct", "forwarded"])
@pytest.mark.parametrize(
    "separate", [True, False], ids=["statement", "attribute"]
)
def test_outside_code_retains_typed_function_argument(
    tmp_path, direct, separate
):
    interface = dedent("""\
        interface
          subroutine register(p)
            integer, external :: p
          end subroutine
        end interface
        contains""")
    source = (
        (REENTRY / "external.f90")
        .read_text()
        .replace("contains", interface)
        .replace("procedure(touch) :: f", "integer, external :: f")
        .replace("k = f()", "call register(f)")
        .replace("    print '(i0)', k", "")
        .replace("    p => apply", "    call advance()")
        .replace("call p(other)", "call finish()")
    )
    if direct:
        source = source.replace("call apply(touch)", "call register(other)")
    if separate:
        name = "other" if direct else "f"
        source = source.replace(
            f"integer, external :: {name}",
            dedent(f"""\
                integer :: {name}
                external :: {name}"""),
        )

    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source},
        ("work::step", "work::advance"),
        outside_code=("register", "finish"),
    )
    assert [
        item["text"] for item in report["audit"] if item["access"] == "leave"
    ] == [
        "CALL register(other)" if direct else "CALL apply(touch)",
        "CALL finish",
    ]


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize(
    ("interface", "access"), [("read_at", "publish"), ("other", "leave")]
)
def test_callback_interface_controls_reentry(
    tmp_path, internal, interface, access
):
    source = (
        (REENTRY / "pure.f90")
        .read_text()
        .replace("procedure(read_at)", f"procedure({interface})")
    )
    scope = "work"
    if internal:
        scope = "work::step"
        source = source.replace("end subroutine step", "contains").replace(
            "end module",
            dedent("""\
                end subroutine step
                end module"""),
        )

    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source},
        ("work::step", "work::advance", f"{scope}::apply"),
    )
    (call,) = [item for item in report["audit"] if item["text"] == "k = f(1)"]
    assert call["calls"] == ["$unresolved", f"{scope}::read_at"]
    assert call["access"] == access


@pytest.mark.cuda
def test_pure_callback_reads_device_write_and_keeps_epoch(
    tmp_path, resident_builder
):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (REENTRY / "pure.f90",),
        {"main": REENTRY / "main.f90"},
        ("work::step", "work::advance"),
    )
    output = check_queue_modes(binaries, "main", tmp_path, launches=4)
    assert output == "1\n2\n3\n4\n"
