"""
Exported resident entries are compiled in process, exactly as the command line
compiles them.
"""

import json
import os
import re
from pathlib import Path
from textwrap import dedent

import pytest

from compiler.frontend.source_effects import SourceEffects
from compiler.ir import CompilationError
from compiler.scopes.resident_entries import (
    compile_resident_entries,
    compile_resident_entry,
    export_resident_entries,
    make_compiling_pool,
)
from compiler.scopes.resident_facts import ExportFacts
from compiler.tests.cli_support import ROOT, run_compiler
from compiler.tests.resident_application_support import (
    prepare_sources,
    read_compiler_report,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = dedent("""\
    module grid
    integer :: nx
    real(8) :: dx
    end module
    module fields
    use grid
    contains
    subroutine step(a,b)
    real(8),intent(inout)::a(-1:),b(-1:)
    integer::i
    do i=1,nx
    a(i)=a(i)+dx
    enddo
    end subroutine
    subroutine carried(b)
    real(8),intent(inout)::b(-1:)
    integer::i
    do i=2,nx
    b(i)=b(i-1)+1
    enddo
    end subroutine
    end module
    """)


def export(tmp_path, routines=("fields::step", "fields::carried")):
    """
    Export the entries of `routines` in SOURCE.

    Nothing of it may be rejected.
    """
    source = tmp_path / "input.f90"
    source.write_text(SOURCE)
    result = export_resident_entries(
        [source], list(routines), tmp_path / "exported"
    )
    assert not result["rejected"]
    return result


def test_supported_entries_are_written_and_rejected_span_stays_with_caller(
    tmp_path,
):
    exported = export(tmp_path)
    record = compile_resident_entries(exported, tmp_path / "entries")
    assert json.loads(
        (tmp_path / "entries/device-entries.json").read_text()
    ) == json.loads(json.dumps(record))
    (item,) = record["entries"]
    assert item["entry_nests"]["routine"] == "fields::step"
    directory = Path(item["directory"])
    assert directory.name == item["entry_nests"]["source_identity"][:16]

    # The entry's own files: the scoped runtime they include is the one the
    # application builds once.
    assert {path.name for path in directory.iterdir()} == {
        "shared_entry.cu",
        "shared_interface.f90",
        "runtime.hpp",
        "compiler-report.json",
    }

    report = read_compiler_report(directory)
    assert report["supported"]
    assert report["scoped"] == json.loads(json.dumps(item["entry"]))
    assert all(
        region["gpu_available"] for region in item["entry"]["region_execution"]
    )
    assert item["entry"]["argument_order"][:2] == ["context", "mode"]

    # The loop-carried nest is the compiler's rejection, with the span the
    # caller keeps native.
    (rejection,) = record["rejected"]
    original = next(
        entry
        for entry in exported["entries"]
        if entry["routine"] == "fields::carried"
    )
    assert (
        rejection["routine"],
        rejection["first_line"],
        rejection["last_line"],
    ) == (
        "fields::carried",
        original["first_line"],
        original["last_line"],
    )
    assert "Cannot parallelize" in rejection["reason"]
    assert not (
        tmp_path / "entries" / original["source_identity"][:16]
    ).exists()


def test_entries_compiled_at_same_time_are_those_compiled_one_by_one(
    tmp_path,
):
    exported = export(tmp_path)
    pool = make_compiling_pool(2)
    assert pool is not None
    try:
        records = [
            compile_resident_entries(exported, tmp_path / name, pool=using)
            for name, using in (("one", None), ("two", pool))
        ]
    finally:
        pool.shutdown()
    one, two = (
        json.dumps(record).replace(str(tmp_path / name), "@")
        for record, name in zip(records, ("one", "two"), strict=True)
    )
    assert one == two
    files = [
        sorted(
            (path.relative_to(tmp_path / name), path.read_bytes())
            for path in (tmp_path / name).rglob("*")
            if path.is_file() and path.name != "device-entries.json"
        )
        for name in ("one", "two")
    ]
    assert files[0] == files[1]


def test_in_process_compilation_writes_entry_as_command_line_writes_it(
    tmp_path,
):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "direct"
    )
    result = run_compiler(
        "--input",
        entry["input_path"],
        "--kernel",
        entry["entry"],
        "--opt-level",
        "1",
        "--json",
        "--output-dir",
        str(tmp_path / "cli"),
        "--common-header",
        "runtime.hpp",
        "--host-threads",
        "4",
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        timeout=None,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    # The command line writes the scoped runtime beside the entry as well, for a
    # consumer that does not have it.
    standalone = json.loads(result.stdout)
    assert set(standalone.pop("outputs")) >= set(report.pop("outputs"))
    assert standalone == json.loads(json.dumps(report))
    for path in (tmp_path / "direct").iterdir():
        if path.name != "compiler-report.json":
            assert (
                path.read_bytes() == (tmp_path / "cli" / path.name).read_bytes()
            ), path.name


def test_entry_needs_positive_thread_budget(tmp_path):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    with pytest.raises(CompilationError, match="thread budget"):
        compile_resident_entry(
            entry["input_path"],
            entry["entry"],
            tmp_path / "invalid",
            host_threads=0,
        )
    assert not (tmp_path / "invalid").exists()


def test_lower_bounds_and_scalars_that_are_always_there_are_value_arguments(
    tmp_path,
):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    text = Path(entry["input_path"]).read_text()
    assert "integer, value, intent(in) :: fort_region_lb_a_1" in text
    assert "integer, value, intent(in) :: nx" in text
    assert "real(8), value, intent(in) :: dx" in text

    # The entry compiles and takes the scalars by value.
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    passing = {
        item["name"]: item["passing"]
        for item in report["scoped"]["scalar_parameters"]
    }
    assert passing == {
        "fort_region_lb_a_1": "value",
        "dx": "value",
        "nx": "value",
    }


def test_helper_whose_array_argument_has_lower_bound_is_copied_from_position_one(
    tmp_path,
):
    source = RESIDENT / "entry_compilation/stencil.f90"
    exported = export_resident_entries(
        [source], ["stencil::slope"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]
    text = Path(entry["input_path"]).read_text()
    helper = text[text.index("contains", text.index("contains") + 1) :]

    # The embedded helper starts the array at one and shifts each index
    # by the original lower bound.
    assert "a(:)" in helper.replace(" ", "").lower()
    assert "-2:" not in helper.replace(" ", "")
    compact = helper.replace(" ", "")
    assert "a((i+1)-(-2)+1)" in compact
    assert "a((i-1)-(-2)+1)" in compact

    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert report["supported"]

    # A helper that uses such an array as a whole is not copied: its bounds
    # would differ.
    (rejection,) = export_resident_entries(
        [source], ["stencil::scaled"], tmp_path / "whole"
    )["rejected"]
    assert "require element references" in rejection["reason"]


BOUNDED = dedent("""\
    module m
    contains
    subroutine s(a, n)
    real(8), intent(inout) :: a(:,:,:)
    integer, intent(in) :: n(3)
    integer :: i, j, k
    do k = 1, n(3)
      do j = 1, n(2)
        do i = 1, n(1)
          a(i,j,k) = a(i,j,k) + 1
        end do
      end do
    end do
    end subroutine
    end module
    """)


def test_element_that_bounds_loop_is_passed_as_scalar(tmp_path):
    source = tmp_path / "bounded.f90"
    source.write_text(BOUNDED)
    exported = export_resident_entries(
        [source], ["m::s"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]

    # Each bound, which the DO statement's control holds, is a scalar input that
    # stands for its element.
    assert entry["spelled"] == {
        "m::s::fort_fixed_1": "n(3)",
        "m::s::fort_fixed_2": "n(2)",
        "m::s::fort_fixed_3": "n(1)",
    }
    text = Path(entry["input_path"]).read_text().lower()
    assert "do k = 1, fort_fixed_1" in text
    assert "n(3)" not in text
    assert compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )["supported"]

    # The routine's tree is as it was: a second export finds the same
    # elements.
    (again,) = export_resident_entries([source], ["m::s"], tmp_path / "again")[
        "entries"
    ]
    assert again["spelled"] == entry["spelled"]


CONSTANTS = dedent("""\
    module sgs
    implicit none
    integer, parameter :: knd = 8
    contains
    subroutine model(a, b)
    real(knd), intent(in) :: a(:)
    real(knd), intent(out) :: b(:)
    integer :: i
    do i = 1, size(a)
      call third(b(i), a(i))
    end do
    end subroutine
    pure subroutine third(s, x)
    real(knd), intent(out) :: s
    real(knd), intent(in) :: x
    integer, parameter :: wide = 8
    real(wide), parameter :: pi_s = acos(-1._wide)
    real(wide), parameter :: third_pi = pi_s / 3
    s = real(cos(third_pi + x) + pi_s, knd)
    end subroutine
    end module
    """)


def test_named_constant_of_called_routine_is_evaluated_at_entry_call(
    tmp_path,
):
    source = tmp_path / "sgs.f90"
    source.write_text(CONSTANTS)
    exported = export_resident_entries(
        [source], ["sgs::model"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]

    # Only Fortran evaluates ACOS: the call passes each constant as its
    # initializer, in the constant's type.
    assert entry["spelled"] == {
        "sgs::third::pi_s": "real(ACOS(- 1._8), 8)",
        "sgs::third::third_pi": "real(real(ACOS(- 1._8), 8) / 3, 8)",
    }
    text = Path(entry["input_path"]).read_text()
    assert "acos" not in text.lower()
    assert "pi_s" not in text
    assert (
        text.count("real(8), value, intent(in) :: fort_region_parameter_") == 2
    )
    assert compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )["supported"]

    # A name that may not be the intrinsic where the entry is called keeps the
    # nest on the host.
    shadowed = tmp_path / "shadowed.f90"
    shadowed.write_text(
        CONSTANTS.replace(
            "integer :: i\n",
            dedent("""\
                integer :: i
                real(knd) :: acos(2)
                """),
            1,
        )
    )
    (rejection,) = export_resident_entries(
        [shadowed], ["sgs::model"], tmp_path / "shadowed"
    )["rejected"]
    assert "not surely intrinsic" in rejection["reason"]


BRANCHES = dedent("""\
    module sgs
    implicit none
    integer, parameter :: knd = 8
    contains
    subroutine model(visc, strain, n, m)
    integer, intent(in) :: n, m
    real(knd), intent(inout) :: visc(n, m)
    real(knd), intent(in) :: strain(n, m)
    real(knd) :: d
    integer :: i, j
    do j = 1, m  !$fort private(i, j, d)
      do i = 1, n
        if (strain(i, j) > 0) then
          d = strain(i, j) ** 2
          d = max(1._knd, d)
        else
          d = 0
        end if
        visc(i, j) = visc(i, j) + d
      end do
    end do
    end subroutine
    end module
    """)


def test_private_scalar_that_every_branch_sets_needs_no_first_value(tmp_path):
    source = tmp_path / "sgs.f90"
    source.write_text(BRANCHES)
    exported = export_resident_entries(
        [source], ["sgs::model"], tmp_path / "exported"
    )
    assert not exported["rejected"]
    (entry,) = exported["entries"]
    text = Path(entry["input_path"]).read_text()

    # Nothing stands between the two loops, so both of them run in parallel.
    assert (
        dedent("""\
            DO j = 1, m
              !$fort private(i, j, d)
              DO i = 1, n
            """)
        in text
    )
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "entry"
    )
    assert "schedule fastest-first [i,j]" in report["execution_plan"]

    # Set in one branch only, it may be read as the loop's OpenMP directive left
    # it: each iteration of that loop gives it a value first, and that loop
    # alone runs in parallel.
    partly = tmp_path / "partly.f90"
    partly.write_text(
        BRANCHES.replace(
            """\
    else
      d = 0
""",
            "",
        )
    )
    exported = export_resident_entries(
        [partly], ["sgs::model"], tmp_path / "partly"
    )
    (entry,) = exported["entries"]
    assert (
        dedent("""\
            DO j = 1, m
            d = 0
              !$fort private(i, j, d)
              DO i = 1, n
            """)
        in Path(entry["input_path"]).read_text()
    )
    report = compile_resident_entry(
        entry["input_path"], entry["entry"], tmp_path / "partly-entry"
    )
    assert "schedule fastest-first [j]" in report["execution_plan"]


def test_scalar_that_one_loop_makes_private_keeps_value_another_loop_leaves(
    tmp_path,
):
    # The second loop shares d, and the statement after it reads what its last
    # iteration left there.
    source = tmp_path / "sgs.f90"
    source.write_text(
        BRANCHES.replace(
            "end do\nend subroutine",
            """end do
do j = 1, m
  d = strain(1, j)
  visc(1, j) = 2 * d
end do
visc(1, 1) = d
end subroutine""",
        )
    )
    exported = export_resident_entries(
        [source], ["sgs::model"], tmp_path / "exported"
    )

    # The loop that makes d private is an entry; the one that shares it stays on
    # the host.
    assert [
        (item["first_line"], item["last_line"]) for item in exported["entries"]
    ] == [(11, 21)]
    assert [
        (item["first_line"], item["reason"]) for item in exported["rejected"]
    ] == [(22, "inline loop-written scalar is live after the entry nests")]


def test_named_loop_gives_its_private_scalars_their_first_values(tmp_path):
    source = tmp_path / "named.f90"
    source.write_text(
        dedent("""\
            module m
            contains
            subroutine s(a, n)
            integer :: n, i
            real :: a(n), t
            outer: do i = 1, n  !$fort private(t)
              if (a(i) > 0) t = a(i)
              a(i) = t
            end do outer
            end subroutine
            end module
            """)
    )
    exported = export_resident_entries(
        [source], ["m::s"], tmp_path / "exported"
    )
    (entry,) = exported["entries"]
    assert (
        dedent("""\
            outer:DO i = 1, n
            t = 0
            """)
        in Path(entry["input_path"]).read_text()
    )


@pytest.mark.parametrize("result", ["", " result(r)"])
def test_nest_that_sets_result_of_its_function_stays_with_function(
    tmp_path, result
):
    # The caller reads the result where the function returns: a nest that leaves
    # it there gives it back.
    value = "r" if result else "f"
    source = tmp_path / "f.f90"
    source.write_text(
        dedent(f"""\
            module m
            contains
            function f(a, n){result}
            integer :: n, i
            real :: a(n), {value}
            {value} = 0
            do i = 1, n
              {value} = a(i) * 2
            end do
            end function
            end module
            """)
    )
    exported = export_resident_entries(
        [source], ["m::f"], tmp_path / "exported"
    )
    assert exported["entries"] == []
    assert [item["reason"] for item in exported["rejected"]] == [
        "inline loop-written scalar is live after the entry nests"
    ]

    # One that only reads the result is an entry like any other.
    source.write_text(
        dedent(f"""\
            module m
            contains
            function f(a, n){result}
            integer :: n, i
            real :: a(n), {value}
            {value} = 2
            do i = 1, n
              a(i) = a(i) * {value}
            end do
            end function
            end module
            """)
    )
    exported = export_resident_entries([source], ["m::f"], tmp_path / "reading")
    assert [
        (item["first_line"], item["last_line"]) for item in exported["entries"]
    ] == [(7, 9)]


LIMITS = dedent("""\
    module limits
    implicit none
    contains
    subroutine sweep(a, dir, closed)
    real(8), intent(inout) :: a(:,:,:)
    integer, intent(in) :: dir
    logical, intent(in) :: closed
    integer :: i, j, k, n(3)
    n(1) = ubound(a, 1) - 1
    n(2) = ubound(a, 2)
    n(3) = ubound(a, 3)
    do k = 1, n(3)
      do j = 1, n(2)
        if (closed) then
          do i = n(dir) + 1, ubound(a, 1)
            a(i, j, k) = 0
          end do
        end if
      end do
    end do
    {then}end subroutine
    end module
    """)


def test_short_array_of_limits_that_nests_only_read_reaches_them_whatever_reads_it_next(
    tmp_path,
):
    def compile_limits(name, then):
        """
        Compile the entry of LIMITS, with the statements `then` after its nest.

        Return the source of the entry and the loops of each schedule of its
        plan, such as `["j,k"]`.
        """
        directory = tmp_path / name
        directory.mkdir()
        source = directory / "limits.f90"
        source.write_text(LIMITS.format(then=then))
        exported = export_resident_entries(
            [source], ["limits::sweep"], directory / "exported"
        )
        assert not exported["rejected"]
        (entry,) = exported["entries"]
        report = compile_resident_entry(
            entry["input_path"], entry["entry"], directory / "entry"
        )
        return Path(entry["input_path"]).read_text(), re.findall(
            r"schedule fastest-first \[(.*?)\]", report["execution_plan"]
        )

    # A host statement reads the array after the nest.
    # The nest only reads it too, so it takes the values: the bounds of the
    # loops ahead of where its own copy is filled are the values themselves.
    text, schedules = compile_limits("one", "a(1, 1, 1) = n(1)\n")
    assert (
        dedent("""\
            DO k = 1, fort_region_value_5
              DO j = 1, fort_region_value_4
            n(1) = fort_region_value_3
            n(2) = fort_region_value_4
            n(3) = fort_region_value_5
                IF (closed) THEN
                  DO i = n(dir) + 1, """)
        in text
    )
    assert schedules == ["j,k"]

    # A second nest reads the element n(dir) in every iteration, so the one
    # under the condition may be read ahead of the nests like it: each element
    # is a scalar of the entry, and nothing stands between the loops.
    text, schedules = compile_limits(
        "both",
        dedent("""\
            do k = 1, n(3)
              do j = 1, n(2)
                do i = 1, n(dir)
                  a(i, j, k) = 2 * a(i, j, k)
                end do
              end do
            end do
            """),
    )
    assert " n(" not in text
    assert "      DO i = fort_fixed_3 + 1, " in text
    assert "    DO i = 1, fort_fixed_3\n" in text
    assert schedules == ["j,k", "i,j,k"]


def test_trace_ids_of_entry_are_same_wherever_it_stands(tmp_path):
    (entry,) = export(tmp_path, ("fields::step",))["entries"]
    ids = []
    for place in ("one", "two"):
        (tmp_path / place).mkdir()
        source = tmp_path / place / Path(entry["input_path"]).name
        source.write_text(Path(entry["input_path"]).read_text())
        compile_resident_entry(
            str(source), entry["entry"], tmp_path / place / "entry"
        )
        text = (tmp_path / place / "entry" / "shared_entry.cu").read_text()
        ids.append(
            re.findall(
                r"TracePosition \w+\(fort_context, (\"\w+\".*?)\);", text
            )
        )
    assert ids[0]
    assert ids[0] == ids[1]


def test_pointer_component_does_not_hide_binding_from_selection(tmp_path):
    source = RESIDENT / "application/binding_pointer.f90"
    result, _ = prepare_sources(tmp_path, (source,), (), reach=("work::step",))
    assert result["selection"]["entries"] == 1
    (call,) = result["audit"]
    assert set(call["calls"]) == {"$unresolved", "work::touch"}
    assert call["access"] == "leave"


def test_export_lists_both_bindings_of_each_name(tmp_path):
    result = export_resident_entries(
        [RESIDENT / "application/frames.f90"],
        ["frames::save_all", "frames::frame_save"],
        tmp_path / "export",
    )
    assert result["callees"]["frames::save_all"] == [
        "frames::frame_save",
        "frames::record_save",
    ]
    assert result["callees"]["frames::frame_save"] == [
        "frames::plane_fill",
        "frames::record_fill",
    ]


def test_binding_keyword_limits_selection_and_export(tmp_path):
    source = RESIDENT / "application/set_rest.f90"
    keyword = "frames::by_keyword"
    positional = "frames::by_position"
    result = export_resident_entries(
        [source], [keyword, positional], tmp_path / "export"
    )
    assert set(result["callees"][positional]) == {
        "frames::staggered_setrest",
        "frames::surface_setrest",
        "frames::vtk_setrest",
    }
    assert result["callees"][keyword] == ["frames::staggered_setrest"]

    for caller, entries in ((keyword, 1), (positional, 3)):
        reached, _ = prepare_sources(
            tmp_path / caller, (source,), (), reach=(caller,)
        )
        assert reached["selection"]["entries"] == entries


def test_bound_function_accepts_only_visible_keywords(tmp_path):
    source = RESIDENT / "application/binding_interface.f90"
    result = export_resident_entries(
        [source], ["counters::advance", "counters::clear"], tmp_path / "export"
    )
    assert set(result["callees"]["counters::advance"]) == {
        "$external::increment",
        "counters::record",
    }

    # dest names a dummy argument in the body of increment and the
    # passed object of record.
    # Only reset accepts it as a keyword.
    assert result["callees"]["counters::clear"] == ["counters::reset"]


@pytest.mark.parametrize(
    ("imported", "declaration"),
    [
        ("put", ""),
        ("update_interface", "procedure(update_interface) :: put"),
    ],
)
def test_missing_binding_interface_keeps_possible_external_writer(
    tmp_path, imported, declaration
):
    source = tmp_path / "work.f90"
    source.write_text(
        dedent(f"""\
        module work
          use api, only: {imported}
          {declaration}
          type box
          contains
            procedure, nopass :: update => put
          end type
        contains
          subroutine step(b, a)
            type(box) :: b
            integer :: a
            call b%update(values=a)
          end subroutine
        end module
        subroutine put(dest)
          integer :: dest
          dest = 1
        end subroutine
        """)
    )
    result = export_resident_entries(
        [source], ["work::step"], tmp_path / "export"
    )
    assert result["callees"]["work::step"] == ["$external::put"]
    (call,) = result["host_statements"]
    assert call["opaque"]


@pytest.mark.parametrize("binding", ["bind(c)", ""])
def test_binding_keyword_excludes_writer_with_visible_interface(
    tmp_path, binding
):
    source = tmp_path / "work.f90"
    template = RESIDENT / "application/outside_binding.f90"
    source.write_text(template.read_text().replace("bind(c)", binding))
    result = export_resident_entries(
        [source], ["work::step"], tmp_path / "export"
    )
    keyword, positional = [
        item
        for item in result["host_statements"]
        if item["routine"] == "work::step"
    ]
    assert keyword["calls"] == ["work::get"]
    assert keyword["arrays"][0]["access"] == "read"
    assert set(positional["calls"]) == {"work::get", "$unresolved"}
    assert positional["arrays"][0]["access"] == "write"


def test_selection_and_export_follow_defined_operator(tmp_path):
    source = RESIDENT / "application/defined_operator.f90"
    selected = ["ops::step"]
    reached, _ = prepare_sources(
        tmp_path, (source,), (), reach=tuple(selected), outside_code=("mpi_*",)
    )
    result = export_resident_entries(
        [source], selected, tmp_path / "export", outside_code=("mpi_*",)
    )
    assert reached["selection"]["entries"] == 2
    assert result["callees"]["ops::step"] == ["ops::touch"]
    assert [
        (item["text"], item.get("opaque", False))
        for item in result["host_statements"]
    ] == [("CALL missing", True), ("DO i = 1, SIZE(a) a(i) = x END DO", False)]


def test_selection_and_export_follow_block_local_binding(tmp_path):
    source = tmp_path / "work.f90"
    source.write_text(
        dedent("""\
        module work
          integer :: a(6)
        contains
          subroutine touch()
            integer :: i
            do i = 1, size(a)
              a(i) = a(i) + 1
            end do
          end subroutine
          subroutine step()
            block
              type box
              contains
                procedure, nopass :: foo => touch
              end type
              type(box) :: obj
              call obj%foo()
            end block
          end subroutine
        end module
        """)
    )
    result, _ = prepare_sources(tmp_path, (source,), (), reach=("work::step",))
    assert result["selection"]["entries"] == 1
    export = export_resident_entries(
        [source], ["work::step"], tmp_path / "export"
    )
    assert export["callees"]["work::step"] == ["work::touch"]


def test_separate_dimension_keeps_array_specific_reachable(tmp_path):
    source = tmp_path / "work.f90"
    source.write_text(
        dedent("""\
        module work
          integer :: a(10)
          interface run
            module procedure scalar, vector
          end interface
        contains
          subroutine scalar(x, y)
            integer :: x, y
          end subroutine
          subroutine vector(x)
            integer :: x(:), i
            do i = 1, size(a)
              a(i) = x(i)
            end do
          end subroutine
          subroutine step()
            integer :: x
            dimension x(10)
            call run(x)
          end subroutine
        end module
        """)
    )
    result, _ = prepare_sources(tmp_path, (source,), (), reach=("work::step",))
    assert result["selection"]["entries"] == 1
    export = export_resident_entries(
        [source], ["work::step"], tmp_path / "export"
    )
    assert "work::vector" in export["callees"]["work::step"]


def test_runtime_module_mention_in_comment_does_not_import(tmp_path):
    source = tmp_path / "work.f90"
    source.write_text(
        dedent("""\
        module work
          ! No USE fort_scoped_memory here.
        end module
        """)
    )
    facts = ExportFacts(SourceEffects([source]))
    assert (
        facts.get_call_model().modules.resolver.find_module(
            "fort_scoped_memory"
        )
        is None
    )
