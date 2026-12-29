"""Callbacks registered in submodules can run during later Outside calls."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    check_queue_modes,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

MODULE = dedent("""\
    module m
      use iso_c_binding
      implicit none
      integer :: w(64), seen
      interface
        module subroutine register()
        end subroutine
        subroutine ext_set(p) bind(c, name="save_callback")
          use iso_c_binding
          type(c_funptr), value :: p
        end subroutine
        subroutine ext_run() bind(c, name="finish")
        end subroutine
      end interface
    contains
      subroutine note() bind(c)
        seen = w(1)
      end subroutine
      subroutine fill(a,n)
        integer :: n, a(n), i
        do i=1,n
          a(i)=2+i
        end do
      end subroutine
      subroutine step(total)
        integer :: total
        call fill(w,64)
        call ext_run()
        total = seen
      end subroutine
    end module
    """)
SUBMODULE = dedent("""\
    submodule (m) impl
    contains
      module subroutine register()
        call ext_set(c_funloc(note))
      end subroutine
    end submodule
    """)
MAIN = dedent("""\
    program main
      use m
      integer :: total
      w=-5
      call register()
      !$fort enter
      call step(total)
      !$fort leave
      !$fort close
      print '(i0)', total
    end program
    """)

REGISTER = "call ext_set(c_funloc(note))"
OUTSIDE = ("ext_set", "ext_run")


def prepare(
    tmp_path,
    module=MODULE,
    submodule=SUBMODULE,
    main=MAIN,
    outside=OUTSIDE,
    fortran=None,
):
    return prepare_sources(
        tmp_path,
        {"m.f90": module, "impl.f90": submodule, "main.f90": main},
        ("m::fill", "m::step"),
        outside_code=outside,
        fortran=fortran,
    ).select_source("m.f90")


def test_outside_call_observes_array_after_submodule_registration(tmp_path):
    report, text = prepare(tmp_path)
    (access,) = report["audit"]
    assert access["text"] == "CALL ext_run"
    assert "m::note" in access["calls"]
    assert access["arrays"] == ["w"]
    assert (
        "resident%observe("
        in text.split("call fill(w,64)")[1].split("call ext_run()")[0]
    )


@pytest.mark.cuda
@pytest.mark.parametrize("location", ["submodule", "main"])
def test_callback_reads_device_write(tmp_path, resident_builder, location):
    main, submodule = MAIN, SUBMODULE
    if location == "main":
        main = MAIN.replace("call register()", REGISTER)
        submodule = SUBMODULE.replace(REGISTER, "")
    report, _ = prepare(
        tmp_path,
        submodule=submodule,
        main=main,
        fortran=resident_builder.get_fortran(),
    )
    assert run_callback(tmp_path, resident_builder, report, launches=1) == "3\n"


def run_callback(tmp_path, resident_builder, report, launches):
    library = str(RESIDENT / "callbacks/library.c")
    report["sources"].append(
        {"original": library, "resident": library, "changed": False}
    )
    binaries = resident_builder(
        report,
        tmp_path / "build",
        programs={"main": tmp_path / "main.f90"},
        name="callbacks",
    )
    return check_queue_modes(binaries, "main", tmp_path, launches=launches)


def test_separate_module_procedure_preserves_known_and_unknown_targets(
    tmp_path,
):
    header = dedent("""\
        module subroutine register(cb)
          procedure() :: cb
        """)
    module = (
        MODULE.replace("module subroutine register()", header)
        .replace('bind(c, name="save_callback")', "")
        .replace("type(c_funptr), value :: p", "procedure() :: p")
    )
    submodule = dedent("""\
        submodule (m) impl
        contains
          module procedure register
            call ext_set(cb)
          end procedure
        end submodule
        """)
    report, text = prepare(
        tmp_path,
        module,
        submodule,
        MAIN.replace("call register()", "call register(note)"),
    )
    (access,) = report["audit"]
    assert access["text"] == "CALL ext_run"
    assert "m::note" in access["calls"]
    assert access["access"] == "leave"
    assert (
        "resident%end_epoch()"
        in text.split("call fill(w,64)")[1].split("call ext_run()")[0]
    )


def write_registration(private=True):
    submodule = dedent("""\
        submodule (m) impl
        contains
          module procedure register
            call ext_set(c_funloc(update))
          end procedure
          subroutine update() bind(c)
            w(1) = 2*w(1) + 10
          end subroutine
        end submodule
        """)
    steps = dedent("""\
        call fill(w,64)
        call ext_run()
        call fill(w,64)
        total = w(1)
        """)
    module = MODULE.replace("a(i)=2+i", "a(i)=a(i)+2+i").replace(
        "total = seen", steps
    )
    if not private:
        module = module.replace("seen = w(1)", "w(1) = 2*w(1) + 10")
        submodule = SUBMODULE
    return module, submodule


def test_private_callback_protects_later_outside_calls(tmp_path):
    report, text = prepare(tmp_path, *write_registration())
    calls = [
        access for access in report["audit"] if access["text"] == "CALL ext_run"
    ]
    assert len(calls) == 2
    for access in calls:
        assert "m:impl::update" in access["calls"]
        assert access["access"] == "leave"
        before, text = text.split("call ext_run()", 1)
        assert "resident%end_epoch()" in before.split("call fill(w,64)")[-1]


@pytest.mark.cuda
@pytest.mark.parametrize(("private", "launches"), [(True, 1), (False, 3)])
def test_callback_and_entries_see_intervening_writes(
    tmp_path, resident_builder, private, launches
):
    # A private callback ends the epoch before its first invocation in step.
    report, _ = prepare(
        tmp_path,
        *write_registration(private),
        fortran=resident_builder.get_fortran(),
    )
    # Registration writes 0. Entries add 3 and callbacks write 16 and 48.
    assert run_callback(tmp_path, resident_builder, report, launches) == "51\n"


def test_direct_submodule_call_ends_epoch(tmp_path):
    module = MODULE.replace("call ext_run()", "call register()")
    report, text = prepare(tmp_path, module)
    (access,) = report["audit"]
    assert access["access"] == "leave"
    assert (
        "resident%end_epoch()"
        in text.split("call fill(w,64)")[1].split("call register()")[0]
    )


@pytest.mark.parametrize(
    ("registration", "outside"),
    [
        ("", OUTSIDE),
        (REGISTER, ("ext_run",)),
    ],
)
def test_unrelated_described_call_stays_narrow(tmp_path, registration, outside):
    report, _ = prepare(
        tmp_path,
        submodule=SUBMODULE.replace(REGISTER, registration),
        outside=outside,
    )
    assert report["audit"] == []


def test_submodule_callback_component_keeps_possible_targets(tmp_path):
    module = MODULE.replace('bind(c, name="save_callback")', "").replace(
        "type(c_funptr), value :: p", "procedure() :: p"
    )
    module = module.replace("note() bind(c)", "note()")
    submodule = dedent("""\
        submodule (m) impl
          type handler
            procedure(), pointer, nopass :: cb => note
          end type
        contains
          module subroutine register()
            type(handler) :: obj
            if (w(1) > 0) obj%cb => update
            call ext_set(obj%cb)
          end subroutine
          subroutine update()
            w(1) = 0
          end subroutine
        end submodule
        """)
    report, _ = prepare(tmp_path, module, submodule)
    (access,) = report["audit"]
    assert access["access"] == "leave"
    assert {"m::note", "m:impl::update"} <= set(access["calls"])


def test_saved_function_pointer_guards_unknown_callback(tmp_path):
    module = MODULE.replace('bind(c, name="save_callback")', "").replace(
        "type(c_funptr), value :: p", "class(*) :: p"
    )
    registration = dedent("""\
        type(c_funptr) :: saved
        saved = c_funloc(note)
        call ext_set(saved)
        """)
    report, _ = prepare(
        tmp_path, module, SUBMODULE.replace(REGISTER, registration)
    )
    (access,) = report["audit"]
    assert access["access"] == "leave"
