"""Host access follows pointer components to arrays kept by Entries."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import (
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = dedent("""\
    module frames
      implicit none
      type frame
        real(8), allocatable :: s(:,:)
      end type
      type holder
        real(8), pointer :: p(:,:) => null()
      end type
      type link_type
        type(frame), pointer :: f => null()
      end type
      type(link_type) :: link
      type(frame), target :: d, other
      type(holder) :: one, h(2)
    contains
      subroutine fill_s(d,n)
        type(frame) :: d
        integer :: n,i
        do i=1,n
          d%s(i,1) = 2
        end do
      end subroutine
      subroutine increment(d,n)
        type(frame) :: d
        integer :: n,i
        do i=1,n
          d%s(i,1) = d%s(i,1) + 1
        end do
      end subroutine
      subroutine run()
        one%p => d%s
        call fill_s(d,64)
        print *, int(one%p(1,1))
        one%p(1,1) = 7
        call increment(d,64)
        print *, int(one%p(1,1))
        one%p => other%s
        call fill_s(d,64)
        print *, int(one%p(1,1))
        one%p => d%s
        print *, int(one%p(1,1))
        nullify(one%p)
        if (associated(one%p)) print *, int(one%p(1,1))

        h(2)%p => d%s
        d%s(1,1) = -5
        call fill_s(d,64)
        print *, int(h(2)%p(1,1))
        h(2)%p(1,1) = 7
        call increment(d,64)
        print *, int(h(2)%p(1,1))

        link%f => d
        call fill_s(d,64)
        call ext(link)
        call increment(d,64)
        print *, int(d%s(1,1))
      end subroutine
    end module
    """)
ROUTINES = ("frames::*",)


MAIN = dedent("""\
    program main
      use frames
      implicit none
      allocate(d%s(64,1), other%s(64,1), source=-5d0)
      !$fort enter
      call run()
      !$fort leave
      !$fort close
    end program
    """)


OUTSIDE = dedent("""\
    subroutine ext(obj)
      use frames, only: link_type
      type(link_type) :: obj
      obj%f%s(1,1) = 10 * obj%f%s(1,1)
    end subroutine
    """)


def prepare_run(tmp_path, outside=("ext",), source=SOURCE):
    _, text = prepare_sources(
        tmp_path, {"frames.f90": source}, ROUTINES, outside_code=outside
    ).select_source("frames.f90")
    return read_routine_text(text, "run")


def test_fixed_pointer_component_follows_target(tmp_path):
    run = "".join(prepare_run(tmp_path).lower().split()).split("h(2)%p=>")[0]
    show = "print*,int(one%p(1,1))"
    read, after_read = run.split("callfill_s(d,64)", 1)[1].split(show, 1)
    write, _ = after_read.split("one%p(1,1)=7", 1)
    assert "associated(one%p)" in write
    assert "resident%host_takes" in write
    assert "resident%held(one%p)" in write

    rebound = run.rsplit("one%p=>d%s", 1)[1]
    guard = run.split("nullify(one%p)")[1]
    assert guard.index("if(associated(one%p))then") < guard.index(
        "resident%observe"
    )
    assert guard.index(show) < guard.rindex("endif")
    for section in (read, rebound.split(show)[0], guard.split(show)[0]):
        assert "associated(one%p)" in section
        assert "resident%observe" in section
        assert "resident%held(one%p)" in section
    assert "resident%publish" not in run
    assert "resident%end_epoch" not in run


@pytest.mark.parametrize("target", ["h(2)%p", "one%p"])
def test_uncertain_pointer_target_is_published(tmp_path, target):
    source = SOURCE
    if target == "one%p":
        source = source.replace("p(:,:) => null()", "p(:,:)")
    run = prepare_run(tmp_path, source=source).split(f"{target} =>")[1]
    read, write, _ = run.split(f"print *, int({target}(1,1))")
    assert "resident%publish" in read.split("call fill_s(d,64)")[1]
    assert "resident%publish" in write.split(f"{target}(1,1) = 7")[0]


@pytest.mark.parametrize("outside", [("ext",), ()], ids=["outside", "unknown"])
def test_handed_object_reaches_arrays_behind_pointer(tmp_path, outside):
    run = prepare_run(tmp_path, outside)
    before = run.rsplit("call fill_s(d,64)", 1)[1].split("call ext(link)")[0]
    assert "resident%publish" in before or "resident%end_epoch" in before


def test_handed_object_checks_pointer_target(tmp_path):
    run = prepare_run(
        tmp_path, source=SOURCE.replace("call ext(link)", "call ext(one)")
    )
    before = run.rsplit("call fill_s(d,64)", 1)[1].split("call ext(one)")[0]
    assert "associated(one%p)" in before
    assert "resident%host_takes" in before
    assert "resident%held(one%p)" in before
    assert "resident%publish" not in before


def test_table_pointer_keeps_precise_list_access(tmp_path):
    source = (RESIDENT / "application/walls.f90").read_text()
    source = (
        source.replace("faces(2)", "faces(2,2)")
        .replace("faces(i)", "faces(i,j)")
        .replace("integer :: i, k, n", "integer :: i, k, n, j")
        .replace("res = 0", "j = 1\nres = 0")
    )
    _, text = prepare_sources(
        tmp_path, {"walls.f90": source}, ("walls::fluxes", "walls::mean")
    ).select_source("walls.f90")
    mean = text.split("function mean")[1]
    assert "resident%publish" not in mean
    assert "resident%observe_field(c_loc(faces(fort_t1, fort_t2)%points" in mean


@pytest.mark.cuda
def test_pointer_components_and_outside_writes(tmp_path, resident_builder):
    project, _ = prepare_sources(
        tmp_path,
        {"frames.f90": SOURCE, "main.f90": MAIN},
        ROUTINES,
        outside_code=("ext",),
        fortran=resident_builder.get_fortran(),
    )
    # Outside code is available only when linking.
    library = tmp_path / "outside.f90"
    library.write_text(OUTSIDE)
    project["sources"].append(
        {"original": str(library), "resident": str(library), "changed": False}
    )
    binaries = resident_builder(
        project,
        tmp_path / "built",
        programs={"links": tmp_path / "main.f90"},
        name="links",
    )
    output = check_queue_modes(binaries, "links", tmp_path, launches=7)
    assert output.split() == ["2", "8", "-5", "2", "2", "8", "21"]
