"""Host access to arrays handed to Entries through their owners."""

from pathlib import Path
from textwrap import dedent, indent

import pytest

from compiler.resident.build import FORTRAN_OPTIONS
from compiler.tests.resident_application_support import (
    build_programs,
    check_prepared_fortran,
    check_queue_modes,
    prepare_sources,
    read_routine_text,
    write_if_action,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "array_owners/frames.f90"
ROUTINES = ("frames::*",)
MAIN = RESIDENT / "array_owners/main.f90"


def prepare_run(tmp_path, source, *, outside=()):
    name = source.name if isinstance(source, Path) else SOURCE.name
    _, text = prepare_sources(
        tmp_path, {name: source}, ROUTINES, outside_code=outside
    ).select_source(name)
    return read_routine_text(text, "run")


def check_owners(tmp_path, resident_builder, source, *, launches):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"frames.f90": source},
        {"owners": MAIN},
        ROUTINES,
        fortran_options=(*FORTRAN_OPTIONS, "-fcheck=bounds"),
    )
    return check_queue_modes(binaries, "owners", tmp_path, launches=launches)


@pytest.mark.parametrize("dtype", ["real(8)", "integer"])
def test_element_array_read_after_plain_argument(tmp_path, dtype):
    source = SOURCE.read_text().replace("real(8)", dtype)
    run = prepare_run(tmp_path, source)
    for owner in ("d", "g(2)", "al", "p", "g(k)"):
        assert f"resident%held({owner}%s)" in run
        assert f"allocated({owner}%s)" in run
    for check, owner in (("allocated", "al"), ("associated", "p")):
        assert run.index(f"{check}({owner})") < run.index(
            f"allocated({owner}%s)"
        )
        assert f"if (fort_host1) fort_host1 = allocated({owner}%s)" in run
    write = run.split("k = 2")[1].split("g(k)%s(1,1) = 7")[0]
    assert "resident%host_takes" in write
    assert "resident%held(g(k)%s)" in write
    assert "resident%held(other%s)" not in run
    assert "resident%publish" not in run
    assert "resident%end_epoch" not in run


@pytest.mark.cuda
def test_host_changes_element_array_before_next_entry(
    tmp_path, resident_builder
):
    output = check_owners(tmp_path, resident_builder, SOURCE, launches=6)
    assert output.split() == ["2", "2", "2", "-5", "2", "2", "8"]


@pytest.mark.parametrize(
    "read",
    [
        "print *, int(g(k+1)%s(1,1))",
        dedent("""\
            do k = 1, 2
              print *, int(g(k)%s(1,1))
            end do"""),
    ],
)
def test_publish_before_unsafe_element_lookup(tmp_path, read):
    source = SOURCE.read_text().replace("print *, int(g(k)%s(1,1))", read)
    run = prepare_run(tmp_path, source)
    before = run.split("call fill_plain(g(k)%s, 64)")[1].split(
        read.splitlines()[0]
    )[0]
    assert "resident%publish" in before
    assert "resident%held(g(" not in before


def write_run(body):
    source = SOURCE.read_text()
    start = source.index("    call fill_plain(d")
    end = source.index("  end subroutine", start)
    return source[:start] + indent(body, "    ") + "\n" + source[end:]


@pytest.mark.parametrize("block", [False, True])
def test_condition_precedes_indexed_owner_check(tmp_path, block):
    action = "print *, int(g(k)%s(1,1))"
    action = write_if_action(action, block=block)
    source = write_run(
        dedent(f"""\
        call fill_plain(d%s, 64)
        call fill_plain(g(2)%s, 64)
        k = 0
        if (d%s(1,1) < 0) {action}""")
    )
    run = "".join(prepare_run(tmp_path, source).lower().split()).split("k=0")[1]
    assert (
        run.index("resident%held(d%s)")
        < run.index("if(d%s(1,1)<0)then")
        < run.index("allocated(g(k)%s)")
        < run.index("resident%held(g(k)%s)")
        < run.index("print*,int(g(k)%s(1,1))")
    )


@pytest.mark.cuda
def test_condition_skips_invalid_owner(tmp_path, resident_builder):
    source = write_run(
        dedent("""\
        call fill_plain(d%s, 64)
        call fill_plain(g(2)%s, 64)
        k = 0
        if (d%s(1,1) < 0) print *, int(g(k)%s(1,1))
        if (d%s(1,1) < 0) then
          print *, int(g(k)%s(1,1))
        end if
        k = 2
        if (d%s(1,1) > 0) print *, int(g(k)%s(1,1))
        if (d%s(1,1) > 0) then
          print *, int(g(k)%s(1,1))
        end if""")
    )
    output = check_owners(tmp_path, resident_builder, source, launches=2)
    assert output.split() == ["2", "2"]


@pytest.mark.parametrize(
    "expression", ["(int(g(k)%s(1,1)),k=1,2)", "[(int(g(k)%s(1,1)),k=1,2)]"]
)
def test_publish_when_implied_do_selects_owner(tmp_path, expression):
    source = write_run(
        dedent(f"""\
        call fill_plain(g(2)%s, 64)
        k = 1
        print *, {expression}""")
    )
    run = prepare_run(tmp_path, source).split("k = 1")[1].split("print")[0]
    assert "resident%publish()" in run
    assert "resident%held(g(" not in run


@pytest.mark.cuda
def test_changed_owner_index(tmp_path, resident_builder):
    source = write_run(
        dedent("""\
        call fill_plain(g(2)%s, 64)
        k = 1
        print *, (int(g(k)%s(1,1)), k=1,2)
        g(2)%s(1,1) = -5
        call fill_plain(g(2)%s, 64)
        k = 2
        associate (a => g(k))
          k = 1
          print *, int(a%s(1,1))
        end associate""")
    )
    output = check_owners(tmp_path, resident_builder, source, launches=2)
    assert output.split() == ["-5", "2", "2"]


@pytest.mark.parametrize(
    ("owner", "selector", "array"),
    [
        ("g", "g(k)", "a%s"),
        ("g", "g(k)%s", "a"),
        ("e", "e(k)%frame", "a%s"),
        ("c%g", "c%g(k)", "a%s"),
        ("c%g", "c%g(k)%s", "a"),
    ],
)
def test_associate_preserves_selected_owner(tmp_path, owner, selector, array):
    source = write_run(
        dedent(f"""\
        call fill_plain({owner}(2)%s, 64)
        k = 2
        associate (a => {selector})
          k = 1
          print *, int({array}(1,1))
        end associate""")
    )
    run = prepare_run(tmp_path, source).split("k = 1")[1].split("print")[0]
    assert "resident%publish()" in run
    assert "resident%held(" not in run


def write_input(first, owner="g"):
    initial = 2 if first == "other_index" else 0
    source = write_run(
        dedent(f"""\
        character(10) :: buf = '2 7'
        integer, pointer :: pindex
        integer :: other_index
        pindex => k
        k = {initial}
        call fill_plain({owner}(2)%s, 64)
        associate (alias => k)
          read(buf,*) {first},{owner}(k)%s(1,1)
        end associate
        print *, int({owner}(2)%s(1,1))""")
    )
    return dedent("""\
        module idx
          integer, target :: k
        end module
        """) + source.replace("integer :: k", "use idx, only: k, j=>k")


@pytest.mark.parametrize("first", ["k", "j", "alias", "pindex", "other_index"])
@pytest.mark.parametrize("owner", ["g", "c%g"])
def test_read_may_change_owner_index(tmp_path, first, owner):
    run = prepare_run(tmp_path, write_input(first, owner))
    before = run.split(f"call fill_plain({owner}(2)%s, 64)")[1].split(
        "read(buf"
    )[0]
    if first == "other_index":
        assert f"resident%held({owner}(k)%s)" in before
        assert "resident%publish()" not in before
    else:
        assert "resident%publish()" in before
        assert f"allocated({owner}(k)%s)" not in before


@pytest.mark.cuda
def test_renamed_input_sets_owner_index(tmp_path, resident_builder):
    output = check_owners(
        tmp_path, resident_builder, write_input("j"), launches=1
    )
    assert output.split() == ["7"]


@pytest.mark.parametrize(
    ("array", "read"),
    [
        ("e(2)%s", "e(2)%frame%s"),
        ("b(2)%d%s", "b(2)%d%s"),
        ("c%g(k)%s", "c%g(k)%s"),
        ("b(2)%g(k)%s", "b(2)%g(k)%s"),
    ],
)
def test_precise_access_through_nested_owner(tmp_path, array, read):
    source = write_run(
        dedent(f"""\
        k = 2
        call fill_plain({array}, 64)
        print *, int({read}(1,1))
        {read}(1,1) = 7
        call increment({array}, 64)""")
    )
    run = prepare_run(tmp_path, source)
    assert "resident%publish" not in run
    assert "resident%end_epoch" not in run
    assert "resident%observe(" in run
    assert "resident%host_takes(" in run
    assert run.count(f"resident%held({read})") == 2


@pytest.mark.parametrize("array", ["c%g(k+1)%s", "b(k)%g(k+1)%s", "c%al%s"])
def test_publish_for_unknown_nested_owner(tmp_path, array):
    source = write_run(
        dedent(f"""\
        k = 1
        call fill_plain({array}, 64)
        print *, int({array}(1,1))""")
    )
    run = prepare_run(tmp_path, source)
    before = run.split("64)")[1].split("print")[0]
    assert "resident%publish()" in before
    assert "resident%held(" not in before


@pytest.mark.cuda
def test_nested_owner_read_and_write(tmp_path, resident_builder):
    body = ["k = 2"]
    for array in ("e(k)%frame%s", "b(k)%d%s", "c%g(k)%s", "b(k)%g(k)%s"):
        direct = array.replace("%frame", "")
        body.append(
            dedent(f"""\
            allocate({direct}(64,1), source=-5d0)
            call fill_plain({direct}, 64)
            print *, int({array}(1,1))
            {array}(1,1) = 7
            call increment({direct}, 64)
            print *, int({array}(1,1))""")
        )
    output = check_owners(
        tmp_path, resident_builder, write_run("\n".join(body)), launches=8
    )
    assert output.split() == ["2", "8"] * 4


@pytest.mark.parametrize(
    "owner", ["g(2)", "e(2)%frame", "b(2)%d", "c%g(k)", "b(k)%g(2)", "al", "p"]
)
def test_whole_owner_copy_protects_both_directions(tmp_path, owner):
    direct = owner.replace("%frame", "")
    source = write_run(
        dedent(f"""\
        type(frame) :: copy
        k = 2
        call fill_plain({direct}%s, 64)
        copy = {owner}
        call fill_plain({direct}%s, 64)
        {owner} = other""")
    )
    _, read, replace = prepare_run(tmp_path, source).split(
        f"call fill_plain({direct}%s, 64)"
    )
    read = read.split("copy =")[0]
    replace = replace.split(f"{owner} =")[0]
    if owner in {"p", "al"}:
        check = "associated(p)" if owner == "p" else "allocated(al)"
        for before in (read, replace):
            assert before.index(check) < before.index(f"allocated({owner}%s)")
        assert f"resident%held({owner}%s)" in read
        assert f"resident%release({owner}%s)" in replace
    else:
        assert "resident%publish()" in read
        assert "resident%publish()" in replace


@pytest.mark.cuda
def test_whole_owner_shape_change(tmp_path, resident_builder):
    source = write_run((RESIDENT / "array_owners/copy.f90").read_text())
    output = check_owners(tmp_path, resident_builder, source, launches=5)
    assert output.split() == ["64", "2", "72", "8", "2", "2"]


@pytest.mark.parametrize(
    "owner", ["e(2)%frame", "g(k)", "c%g(2)", "b(2)%d", "c%al", "c"]
)
def test_whole_owner_handed_to_outside_code(tmp_path, owner):
    array = "c%g(2)" if owner == "c" else owner.replace("%frame", "")
    source = write_run(
        dedent(f"""\
        k = 2
        call fill_plain({array}%s, 64)
        call consume({owner})""")
    )
    run = prepare_run(tmp_path, source, outside=("consume",))
    before = run.split("64)")[1].split("call consume")[0]
    assert "resident%publish()" in before


@pytest.mark.parametrize("passing", ["reference", "value", "separate"])
def test_indexed_receiver_needs_access_before_copy(tmp_path, passing):
    body = dedent("""\
        call fill_plain(g(2)%s, 64)
        call g(2)%show()""")
    binding = dedent("""\
        contains
          procedure :: show
        end type""")
    source = write_run(body).replace("  end type", indent(binding, "  "), 1)
    attribute = ", value" if passing == "value" else ""
    separate = "value :: self" if passing == "separate" else ""
    show = dedent(f"""\
        subroutine show(self)
          class(frame), intent(in){attribute} :: self
          {separate}
          print *, int(self%s(1,1))
        end subroutine
        end module""")
    run = prepare_run(tmp_path, source.replace("end module", show))
    before = run.split("call fill_plain(g(2)%s, 64)")[1].split(
        "call g(2)%show()"
    )[0]
    if passing == "reference":
        assert "resident" not in before
    else:
        assert "resident%publish()" in before


def write_list_copy(attribute, parent):
    owner = f"{parent}%items(1)"
    source = write_run(
        dedent(f"""\
        type(frame) :: copy
        allocate({parent}%items(2))
        allocate({owner}%s(64,1), source=-5d0)
        call fill_plain({owner}%s, 64)
        copy = {owner}
        print *, int(copy%s(1,1))
        call fill_plain({owner}%s, 64)
        {owner} = other
        call increment({owner}%s, 64)
        print *, int({owner}%s(1,1))""")
    )
    return source.replace(
        "type(frame) :: d, g(2)", f"type(frame), {attribute} :: items(:)"
    )


@pytest.mark.parametrize("attribute", ["allocatable", "pointer"])
@pytest.mark.parametrize("parent", ["b(2)", "c"])
def test_separate_array_in_list_element(tmp_path, attribute, parent):
    run = prepare_run(tmp_path, write_list_copy(attribute, parent))
    owner = f"{parent}%items(1)"
    _, read, replace = run.split(f"call fill_plain({owner}%s, 64)")
    assert "resident%publish()" in read.split("copy =")[0]
    assert "resident%publish()" in replace.split(f"{owner} =")[0]


@pytest.mark.cuda
def test_copy_list_element_in_both_directions(tmp_path, resident_builder):
    source = write_list_copy("allocatable", "b(2)")
    output = check_owners(tmp_path, resident_builder, source, launches=3)
    assert output.split() == ["2", "-4"]


def write_pointer_copy(change):
    return write_run(
        dedent(f"""\
        type(frame) :: copy
        associate (a => p)
          {change}
          call fill_plain(g(1)%s, 64)
          copy = a
          print *, int(copy%s(1,1))
          call fill_plain(g(1)%s, 64)
          print *, int(a%s(1,1))
          a%s(1,1) = 7
          call increment(g(1)%s, 64)
          print *, int(g(1)%s(1,1))
          call fill_plain(g(2)%s, 64)
          a = other
          print *, int(g(2)%s(1,1))
        end associate""")
    )


@pytest.mark.parametrize("change", ["", "p => g(2)", "nullify(p)"])
def test_associate_captures_pointer_target(tmp_path, change):
    run = prepare_run(tmp_path, write_pointer_copy(change))
    _, read, component = run.split("call fill_plain(g(1)%s, 64)")
    direct, replace = component.split("call fill_plain(g(2)%s, 64)")
    assert "resident%held(a%s)" in read.split("copy = a")[0]
    assert direct.count("resident%held(a%s)") == 2
    assert "resident%release(a%s)" in replace.split("a = other")[0]
    assert "associated(p)" not in read + component
    assert "resident%publish" not in read + component


@pytest.mark.cuda
def test_changed_pointer_keeps_original_owner(tmp_path, resident_builder):
    source = write_pointer_copy("p => g(2)")
    output = check_owners(tmp_path, resident_builder, source, launches=4)
    assert output.split() == ["2", "2", "8", "2"]


@pytest.mark.parametrize(
    ("selector", "read"),
    [
        ("p", "a%s(1,1), p%s(1,1)"),
        ("p%s", "a(1,1)"),
    ],
)
def test_publish_when_selector_cannot_identify_target(tmp_path, selector, read):
    source = write_run(
        dedent(f"""\
        associate (a => {selector})
          p => g(2)
          call fill_plain(g(1)%s, 64)
          print *, {read}
        end associate""")
    )
    run = prepare_run(tmp_path, source)
    before = run.split("call fill_plain(g(1)%s, 64)")[1].split("print")[0]
    assert "resident%publish()" in before
    assert "resident%held(p%s)" not in before


TABLE = RESIDENT / "array_owners/table.f90"


@pytest.mark.parametrize("renamed", [False, True])
def test_table_and_list_copies_protect_kept_fields(tmp_path, renamed):
    source = TABLE.read_text()
    if not renamed:
        source = source.replace("joint => point", "point").replace(
            "joint", "point"
        )
    run = prepare_run(tmp_path, source)
    _, *copies = run.split("call fill_plain(b(1)%items,")
    assert len(copies) == 10
    for copy in copies:
        assert "resident%publish()" in copy.split(" = ")[0].split("print")[0]


@pytest.mark.cuda
def test_list_copies_preserve_entry_and_host_writes(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        (TABLE,),
        {"owners": RESIDENT / "array_owners/table_main.f90"},
        ROUTINES,
    )
    output = check_queue_modes(binaries, "owners", tmp_path, launches=10)
    assert output.split() == ["2", "11", "2", "2", "2", "7", "7", "2", "8", "9"]


def test_passing_whole_list_and_reading_field_need_no_publication(tmp_path):
    run = prepare_run(tmp_path, TABLE)
    before, *_ = run.split("call fill_plain(b(1)%items,")
    assert "resident%publish" not in before.split("b(1)%items%v = -5")[1]
    explicit = run.split("b(1) = copy")[1].split("call fill_plain")[0]
    assert "resident%observe_field" in explicit
    assert "resident%publish" not in explicit


@pytest.mark.parametrize("vector", [False, True])
def test_block_import_hiding_integer_reaches_list_field(tmp_path, vector):
    source = TABLE.read_text().split("    copy = b(1)")[0]
    if vector:
        declaration = dedent("""\
            use kinds, only: vertex => point
            integer :: n, i""")
        source = (
            source.replace("real(8) :: v", "real(8) :: v(2)")
            .replace("    integer :: n, i", indent(declaration, "    "))
            .replace("type(joint), target", "type(vertex), target")
            .replace("%v =", "%v(1) =")
        )
    field = "v(1)" if vector else "v"
    source += indent(
        dedent(f"""\
        block
          use tables, only: k => b
          print *, int(k(1)%items(1)%{field})
          call fill_plain(b(1)%items, 64)
          k(1)%items(1)%{field} = 3
        end block
        call fill_plain(b(1)%items, 64)
        print *, int(b(1)%items(1)%{field})
        call fill_plain(b(1)%items, 64)
        b(1)%items(1)%{field} = 3
        end subroutine
        end module
        """),
        "    ",
    )
    run = prepare_run(tmp_path, source)
    _, imported, change, direct, write = run.split(
        "call fill_plain(b(1)%items, 64)"
    )
    before, read = imported.split("use tables, only: k => b")
    assert "resident%" not in before
    for access, table in ((read, "k"), (direct, "b")):
        observe = access.split("print")[0]
        if vector:
            assert "resident%publish()" in observe
        else:
            assert f"lbound({table}," in observe
            assert "resident%observe_field" in observe
            assert "resident%publish()" not in observe
    for access in (change, write):
        assert "resident%publish()" in access.split(" = 3")[0]


def write_table_bounds(alias):
    source = TABLE.read_text().split("    copy = b(1)")[0]
    source = source.replace(
        "type(container) :: copy", "type(container) :: other(2)"
    )
    return source + indent(
        dedent(f"""\
        block
          use tables, only: {alias} => b
          real :: arr(int({alias}(1)%items(1)%v))
          print *, size(arr)
        end block
        call fill_plain(b(1)%items, 64)
        do k = 1, 2
          block
            use tables, only: other => b
            real :: arr(int(other(1)%items(1)%v))
            print *, size(arr)
          end block
        end do
        call fill_plain(b(1)%items, 64)
        block
          real :: arr(int(b(1)%items(1)%v))
          print *, size(arr)
        end block
        end subroutine
        end module
        """),
        "    ",
    )


@pytest.mark.parametrize("alias", ["k", "other", "hidden"])
def test_block_bound_reads_visible_table_only(tmp_path, alias):
    prepared, texts = prepare_sources(
        tmp_path, {"frames.f90": write_table_bounds(alias)}, ROUTINES
    )
    check_prepared_fortran(tmp_path, prepared)
    run = read_routine_text(texts["frames.f90"], "run")
    _, local, loop, direct = run.split("call fill_plain(b(1)%items, 64)")
    for access in (local, loop):
        assert "resident%publish()" in access.split("use tables")[0]
        assert "resident%observe_field" not in access
    assert "resident%observe_field" in direct.split("real :: arr")[0]
    assert "resident%publish()" not in direct


@pytest.mark.cuda
def test_block_bounds_use_current_list_field(tmp_path, resident_builder):
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"frames.f90": write_table_bounds("k")},
        {"owners": RESIDENT / "array_owners/table_main.f90"},
        ROUTINES,
    )
    output = check_queue_modes(binaries, "owners", tmp_path, launches=3)
    assert output.split() == ["2"] * 5
