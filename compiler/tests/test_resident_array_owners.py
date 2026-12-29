"""Host access to arrays handed to Entries through their owners."""

from textwrap import dedent, indent

import pytest

from compiler.resident.build import FORTRAN_OPTIONS
from compiler.tests.resident_application_support import (
    build_programs,
    check_queue_modes,
    prepare_sources,
    read_routine_text,
)
from compiler.tests.source_paths import RESIDENT

SOURCE = RESIDENT / "array_owners/frames.f90"
ROUTINES = ("frames::*",)
MAIN = RESIDENT / "array_owners/main.f90"


@pytest.mark.parametrize("dtype", ["real(8)", "integer"])
def test_element_array_read_after_plain_argument(tmp_path, dtype):
    source = SOURCE.read_text().replace("real(8)", dtype)
    _, text = prepare_sources(
        tmp_path, {"frames.f90": source}, ROUTINES
    ).select_source("frames.f90")
    run = read_routine_text(text, "run")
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
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"frames.f90": SOURCE},
        {"owners": MAIN},
        ROUTINES,
    )
    output = check_queue_modes(binaries, "owners", tmp_path, launches=6)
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
    _, text = prepare_sources(
        tmp_path, {"frames.f90": source}, ROUTINES
    ).select_source("frames.f90")
    run = read_routine_text(text, "run")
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
    if block:
        action = f"then\n  {action}\nend if"
    source = write_run(
        dedent(f"""\
        call fill_plain(d%s, 64)
        call fill_plain(g(2)%s, 64)
        k = 0
        if (d%s(1,1) < 0) {action}""")
    )
    _, text = prepare_sources(
        tmp_path, {"frames.f90": source}, ROUTINES
    ).select_source("frames.f90")
    run = "".join(read_routine_text(text, "run").lower().split()).split("k=0")[
        1
    ]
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
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"frames.f90": source},
        {"owners": MAIN},
        ROUTINES,
        fortran_options=(*FORTRAN_OPTIONS, "-fcheck=bounds"),
    )
    output = check_queue_modes(binaries, "owners", tmp_path, launches=2)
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
    _, text = prepare_sources(
        tmp_path, {"frames.f90": source}, ROUTINES
    ).select_source("frames.f90")
    run = read_routine_text(text, "run").split("k = 1")[1].split("print")[0]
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
    _, binaries = build_programs(
        tmp_path,
        resident_builder,
        {"frames.f90": source},
        {"owners": MAIN},
        ROUTINES,
    )
    output = check_queue_modes(binaries, "owners", tmp_path, launches=2)
    assert output.split() == ["-5", "2", "2"]


@pytest.mark.parametrize(
    ("selector", "array"), [("g(k)", "a%s"), ("g(k)%s", "a")]
)
def test_associate_preserves_selected_owner(tmp_path, selector, array):
    source = write_run(
        dedent(f"""\
        call fill_plain(g(2)%s, 64)
        k = 2
        associate (a => {selector})
          k = 1
          print *, int({array}(1,1))
        end associate""")
    )
    _, text = prepare_sources(
        tmp_path, {"frames.f90": source}, ROUTINES
    ).select_source("frames.f90")
    run = read_routine_text(text, "run").split("k = 1")[1].split("print")[0]
    assert "resident%publish()" in run
    assert "resident%held(g(" not in run
