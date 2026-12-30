"""Outside code may invoke a callback immediately and keep it for later."""

from textwrap import dedent

import pytest

from compiler.tests.resident_application_support import prepare_sources
from compiler.tests.source_paths import RESIDENT

CALLBACKS = RESIDENT / "callbacks"
OUTSIDE = ("register", "finish")


def write_work(form, *, repeat=False):
    """Optionally place a second device write between register and finish."""
    source = (CALLBACKS / f"{form}.f90").read_text()
    if not repeat:
        return source
    loop = source[source.index("    do i") : source.index("    call register")]
    return source.replace("    call finish()", loop + "    call finish()")


@pytest.mark.parametrize("form", ["component", "funloc"])
def test_retained_callback_sees_each_device_write(tmp_path, form):
    source = write_work(form, repeat=True)
    report, text = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    ).select_source("work.f90")

    assert report["selection"]["entries"] == 2
    assert len(report["audit"]) == 2
    for call, finding in zip(OUTSIDE, report["audit"], strict=True):
        assert finding["text"].lower().startswith(f"call {call}")
        assert "work::touch" in finding["calls"]
        assert finding["access"] in {"arrays", "publish"}
        before, text = text.split(f"call {call}", 1)
        assert (
            "resident%publish()" in before or "resident%host_takes(" in before
        )


@pytest.mark.parametrize(
    "source",
    [CALLBACKS / "reentry.f90", CALLBACKS / "replaced.f90"],
    ids=["direct", "replaced"],
)
def test_reentry_ends_epoch_while_temporary_is_live(tmp_path, source):
    report, text = prepare_sources(
        tmp_path,
        (source,),
        ("work::step", "work::advance"),
        outside_code=OUTSIDE,
    ).select_source(source.name)
    assert report["temporaries"] == []
    assert "%work(" not in text
    text = text.split("subroutine step()", 1)[1]
    assert (
        text.index("allocate(old")
        < text.index("resident%end_epoch()")
        < text.index("call register")
        < text.index("deallocate(old)")
    )
    assert [
        finding["access"]
        for finding in report["audit"]
        if "work::touch" in finding["calls"]
    ] == ["leave", "leave"]


def test_unknown_component_target_preserves_known_callback(tmp_path):
    source = (
        write_work("component")
        .replace(
            "subroutine step()",
            dedent("""\
                subroutine step(other)
                  procedure(touch) :: other
                """),
        )
        .replace(
            "obj%cb => touch",
            dedent("""\
                obj%cb => touch
                if (size(a) > 5) obj%cb => other
                """),
        )
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    assert len(report["audit"]) == 2
    for finding in report["audit"]:
        assert "work::touch" in finding["calls"]
        assert finding["access"] == "leave"


def test_unpassed_callback_does_not_widen_described_calls(tmp_path):
    source = (
        write_work("component")
        .replace("obj%cb)", "a(1))")
        .replace("procedure() :: p", "integer :: p")
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    (access,) = report["audit"]
    assert access["access"] == "arrays"
    assert access["arrays"] == ["a"]
    assert "work::touch" not in access["calls"]


def test_retained_named_callback_in_separate_registration(tmp_path):
    source = (
        write_work("component")
        .replace("    call register(obj%cb)\n", "")
        .replace(
            "end module",
            dedent("""\
                subroutine setup()
                  call register(touch)
                end subroutine
                end module
                """),
        )
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    (access,) = report["audit"]
    assert access["text"] == "CALL finish"
    assert "work::touch" in access["calls"]


def test_component_of_unknown_object_keeps_uncertainty(tmp_path):
    source = (
        write_work("component")
        .replace("subroutine step()", "subroutine step(other)")
        .replace("type(handler) :: obj", "type(handler) :: obj, other")
        .replace("call register(obj%cb)", "call register(other%cb)")
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    assert [finding["access"] for finding in report["audit"]] == [
        "leave",
        "leave",
    ]


def test_local_method_of_renamed_type_keeps_callback_out_of_outside_calls(
    tmp_path,
):
    lists = dedent("""\
        module lists
          use missing
          type list
          contains
            procedure :: for_each => list_for_each
          end type
        contains
          subroutine list_for_each(this, action)
            class(list) :: this
            procedure() :: action
            call action()
          end subroutine
        end module
        """)
    module = dedent("""\
        module work
          use lists, only: items => list
        """)
    client = dedent("""\
        subroutine visit()
          type(items) :: obj
          call obj%for_each(touch)
        end subroutine
        end module
        """)
    source = (
        write_work("funloc")
        .replace("module work", module)
        .replace("call register(c_funloc(touch))", "")
        .replace("end module", client)
    )
    report, _ = prepare_sources(
        tmp_path, {"lists.f90": lists, "work.f90": source}, ("work::step",)
    )
    assert report["selection"]["entries"] == 1
    assert report["audit"] == []


@pytest.mark.parametrize("expression", ["(c_funloc(touch))", "addr(touch)"])
def test_c_funloc_keeps_known_target(tmp_path, expression):
    source = write_work("funloc", repeat=True).replace(
        "call register(c_funloc(touch))", f"call register({expression})"
    )
    if expression.startswith("addr"):
        source = source.replace(
            "use iso_c_binding", "use iso_c_binding, addr => c_funloc", 1
        )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    assert report["selection"]["entries"] == 2
    assert len(report["audit"]) == 2
    for finding in report["audit"]:
        assert "work::touch" in finding["calls"]
        assert finding["access"] in {"arrays", "publish"}


def test_registration_that_only_openmp_compiles_counts(tmp_path):
    source = (
        write_work("funloc", repeat=True)
        .replace("use iso_c_binding", "use iso_c_binding, addr => c_funloc", 1)
        .replace(
            "call register(c_funloc(touch))", "!$ call register(addr(touch))"
        )
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    (finding,) = report["audit"]
    assert finding["text"] == "CALL finish"
    assert "work::touch" in finding["calls"]
    assert finding["access"] in {"arrays", "publish"}


@pytest.mark.parametrize(
    "unit",
    [
        dedent("""\
            program main
              use work
              use iso_c_binding, only: c_funloc
              call register(c_funloc(touch))
              call step()
            end program
            """),
        dedent("""\
            integer function setup()
              use work
              use iso_c_binding, only: c_funloc
              setup = 1
              call register(c_funloc(touch))
            end function
            """),
    ],
    ids=["main program", "external function"],
)
def test_registration_outside_modules_counts(tmp_path, unit):
    source = write_work("funloc").replace("call register(c_funloc(touch))", "")
    report, _ = prepare_sources(
        tmp_path,
        {"work.f90": source, "unit.f90": unit},
        ("work::step",),
        outside_code=OUTSIDE,
    )
    (finding,) = report["audit"]
    assert finding["text"] == "CALL finish"
    assert "work::touch" in finding["calls"]


def test_function_of_missing_module_may_be_c_funloc(tmp_path):
    source = (
        write_work("funloc", repeat=True)
        .replace(
            "  implicit none", "  use missing, only: addr\n  implicit none"
        )
        .replace("c_funloc(touch)", "addr(touch)")
        # Without the interface, nothing tells that it takes an address.
        .replace("subroutine register(p) bind(c", "subroutine other(p) bind(c")
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    for finding in report["audit"]:
        assert "work::touch" in finding["calls"]
        assert finding["access"] == "leave"


@pytest.mark.parametrize(
    ("declarations", "value"),
    [
        ("type(fp) :: p", "p"),
        ("type(fp) :: p(1)", "p(1)"),
        (
            dedent("""\
                type stored
                  type(fp) :: p
                end type
                type(stored) :: obj
                """),
            "obj%p",
        ),
    ],
)
def test_saved_c_function_pointer_keeps_uncertainty(
    tmp_path, declarations, value
):
    setup = dedent(f"""\
        integer :: i
        {declarations}
        {value} = c_funloc(touch)
        """)
    source = (
        write_work("funloc", repeat=True)
        .replace("use iso_c_binding", "use iso_c_binding, fp => c_funptr", 1)
        .replace("integer :: i", setup)
        .replace("register(c_funloc(touch))", f"register({value})")
    )
    # A library accepting any type gives no clue about the actual's type.
    source = source.replace(' bind(c, name="save_callback")', "").replace(
        "type(c_funptr), value :: p", "class(*) :: p"
    )
    report, text = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    ).select_source("work.f90")
    assert report["selection"]["entries"] == 2
    assert [finding["access"] for finding in report["audit"]] == [
        "leave",
        "leave",
    ]
    for call in OUTSIDE:
        before, text = text.split(f"call {call}", 1)
        assert "resident%end_epoch()" in before


def test_branch_can_keep_default_callback(tmp_path):
    assignment = dedent("""\
        if (size(a) > 0) go to 10
        obj%cb => touch
        10 continue
        """)
    alternate = dedent("""\
        subroutine alternate()
          a(1) = a(1) + 1
        end subroutine
        subroutine step()
        """)
    source = (
        write_work("component")
        .replace("nopass :: cb", "nopass :: cb => alternate")
        .replace("obj%cb => touch", assignment)
        .replace("subroutine step()", alternate)
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    assert len(report["audit"]) == 2
    for finding in report["audit"]:
        assert {"work::touch", "work::alternate"} <= set(finding["calls"])
        assert finding["access"] == "leave"


def write_pointer_expression(interface):
    """Pass an expression with a C function pointer as one alternative."""
    source = write_work("funloc", repeat=True).replace(
        "call register(c_funloc(touch))",
        "call register(p=merge(c_funloc(touch), c_null_funptr, size(a)>0))",
    )
    if interface is None:
        return source
    return (
        source.replace(
            "use iso_c_binding", "use iso_c_binding, fp => c_funptr", 1
        )
        .replace("      use iso_c_binding", f"      {interface}")
        .replace("type(c_funptr)", "type(fp)")
    )


@pytest.mark.parametrize(
    "interface",
    [None, "use iso_c_binding, fp => c_funptr", "import :: fp", "import"],
)
def test_c_function_pointer_dummy_protects_unknown_expression(
    tmp_path, interface
):
    source = write_pointer_expression(interface)
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    assert [finding["access"] for finding in report["audit"]] == [
        "leave",
        "leave",
    ]
    for finding in report["audit"]:
        assert "work::touch" in finding["calls"]


def test_integer_component_named_like_callback_stays_data(tmp_path):
    types = dedent("""\
        type scalar
          integer :: cb = 3
        end type
        type handler
        """)
    variables = dedent("""\
        type(scalar) :: x
        type(handler) :: obj
        """)
    source = (
        write_work("component")
        .replace("type handler", types)
        .replace("type(handler) :: obj", variables)
        .replace("procedure() :: p", "integer :: p")
        .replace("call register(obj%cb)", "call register(x%cb)")
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    assert report["selection"]["entries"] == 1
    assert report["audit"] == []


def test_user_type_named_c_funptr_keeps_calls_local_to_arguments(tmp_path):
    declaration = dedent("""\
        type c_funptr
          integer :: value
        end type
        interface
        """)
    dummy = dedent("""\
        import :: c_funptr
        type(c_funptr), value :: p
        """)
    source = (
        write_work("component")
        .replace("  interface", declaration)
        .replace("procedure() :: p", dummy)
        .replace("call register(obj%cb)", "call register(c_funptr(3))")
    )
    report, _ = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    )
    assert report["selection"]["entries"] == 1
    assert report["audit"] == []


def test_later_iteration_can_register_replaced_component(tmp_path):
    setup = dedent("""\
        subroutine alternate()
          a(1) = a(1) + 1
        end subroutine
        subroutine step()
        """)
    registration = dedent("""\
        do i = 1, 2
          call register(obj%cb)
          obj = handler(alternate)
        end do
        """)
    source = (
        write_work("component")
        .replace("a(1) = a(1) + 1", "continue")
        .replace("subroutine step()", setup)
        .replace("call register(obj%cb)", registration)
    )
    _, text = prepare_sources(
        tmp_path, {"work.f90": source}, ("work::step",), outside_code=OUTSIDE
    ).select_source("work.f90")
    before, after = text.split("do i = 1, 2")
    assert "resident%end_epoch()" in before
    assert "resident%end_epoch()" in after.split("call finish()")[0]
