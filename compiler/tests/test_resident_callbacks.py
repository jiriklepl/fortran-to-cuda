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


def test_reentry_ends_epoch_while_temporary_is_live(tmp_path):
    source = write_work("reentry")
    report, text = prepare_sources(
        tmp_path,
        {"work.f90": source},
        ("work::step", "work::advance"),
        outside_code=OUTSIDE,
    ).select_source("work.f90")
    assert report["temporaries"] == []
    assert "%work(" not in text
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
            "subroutine step(other)\n    procedure(touch) :: other",
        )
        .replace(
            "obj%cb => touch",
            "obj%cb => touch\n    if (size(a) > 5) obj%cb => other",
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
