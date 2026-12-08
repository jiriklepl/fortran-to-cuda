"""A call that would hand a procedure that sees to its arrays a copy hands it the array itself, or a copy it manages.

A CONTIGUOUS dummy, or one of explicit shape, takes an array that is not
known to be contiguous through a copy that the caller makes and unpacks
again; gfortran 11 makes it for a CONTIGUOUS dummy even where the array is
contiguous. A selected procedure handed the copy keeps the copy's values on
the device, where they are lost when the copy is unpacked.
"""
import subprocess
from pathlib import Path

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import fortran_compiler, required_fortran

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"

pytestmark = pytest.mark.skipif(fortran_compiler() is None, reason="GNU Fortran is required for preprocessing")

# scale doubles an array with an entry; middle hands its dummy on whole, as PostPoisson hands Phi to the
# masked velocity correction in ELMM.
WORK = """module work
  implicit none
  real(8), pointer :: shared(:, :) => null()
contains
  subroutine scale(x)
    real(8), contiguous, intent(inout) :: x(-1:, -1:)
    integer :: i, j
    do j = lbound(x, 2), ubound(x, 2)
      do i = lbound(x, 1), ubound(x, 1)
        x(i, j) = 2 * x(i, j)
      end do
    end do
  end subroutine
  subroutine middle(y)
    real(8), intent(inout) :: y(-1:, -1:)
    call scale(y)
  end subroutine
{more}
end module
"""

# A procedure that hands its own dummy on to middle.
TOP = """  subroutine top(z)
    real(8), intent(inout) :: z(-1:, -1:)
    call middle(z)
  end subroutine"""

MAIN = """program main
  use work
  implicit none
  real(8), allocatable, target :: a(:, :)
  allocate(a(-1:10, -1:10))
  a = 1
  !$fort enter
  {calls}
  !$fort leave
  print *, sum(a)
  !$fort close
end program
"""

# The block in which a call hands a temporary of its own over in place of an array it hands whole.
TEMPORARY = """    block
      use fort_resident_application, only: resident
REAL(KIND = KIND(y)), ALLOCATABLE, TARGET :: fort_copy1(:, :)
      if (resident%active) call resident%observe(resident%held(y))
      allocate(fort_copy1, source=y)
      call scale(fort_copy1)
      if (resident%active) call resident%observe(resident%held(fort_copy1))
      if (resident%active) call resident%host_modify(resident%held(y))
      y = fort_copy1
      if (resident%active) call resident%host_done(resident%held(y))
      if (resident%active) call resident%release(fort_copy1)
      deallocate(fort_copy1)
    end block
"""


def prepared(tmp_path, calls, *, more="", procedures=("work::scale", "work::middle"), **options):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "work.f90").write_text(WORK.format(more=more))
    (tmp_path / "main.f90").write_text(MAIN.format(calls=calls))
    project = ResidentProject((tmp_path / "work.f90", tmp_path / "main.f90"), Selection(procedures), **options)
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    return result, (tmp_path / "prepared/sources/work.f90").read_text()


def procedure(text, name):
    """The text of one subroutine of a source."""
    start = text.index(f"subroutine {name}(")
    return text[start:text.index("end subroutine", start)]


def compiled_tree(result, tmp_path, name):
    """The tree that the compiler makes of a resident source, before it optimizes: where it packs arrays."""
    fortran = required_fortran()
    units = [RUNTIME / "scoped_memory.f90", RUNTIME / "resident_domain.f90", RUNTIME / "resident_application.f90",
             *(Path(entry) / "shared_interface.f90" for entry in result["entries"])]
    build = tmp_path / "build"
    build.mkdir()
    for index, unit in enumerate(units):
        subprocess.run([fortran, "-c", "-fopenmp", "-ffree-line-length-none", str(unit), "-o", f"unit{index}.o"],
                       cwd=build, check=True, capture_output=True, text=True)
    source = next(Path(row["resident"]) for row in result["sources"] if Path(row["resident"]).name == name)
    return subprocess.run([fortran, "-c", "-fopenmp", "-ffree-line-length-none", "-Wall", "-Werror=implicit-interface",
                           "-fdump-tree-original=/dev/stdout", str(source), "-o", "source.o"],
                          cwd=build, check=True, capture_output=True, text=True).stdout


def body(tree, name):
    """What the compiler makes of one procedure."""
    found = tree[tree.index(f"void {name} ("):]
    return found[:found.index("\n}\n")]


def packs(tree, name):
    """Whether the compiler packs an array into a temporary for a call in a procedure: with a pack call, or, as
    gfortran 11 does, with an allocation of its own."""
    return "_gfortran_internal_pack" in body(tree, name) or "__builtin_malloc" in body(tree, name)


def test_a_dummy_that_every_call_hands_a_contiguous_array_is_declared_contiguous(tmp_path):
    result, text = prepared(tmp_path, "call middle(a)")
    # The main program hands middle an allocatable array: nothing is packed where middle hands it on.
    assert result["copies"] == [{"procedure": "work::middle", "dummy": "y", "contiguous": True,
                                 "source": str(tmp_path / "work.f90")}]
    middle = procedure(text, "middle")
    assert "REAL(KIND = 8), INTENT(INOUT), CONTIGUOUS, TARGET :: y(- 1 :, - 1 :)" in middle
    assert "call scale(y)" in middle
    assert "fort_copy" not in text
    # The call hands scale the array itself, which it sees to: no host statement needs anything.
    assert result["audit"] == []
    assert not packs(compiled_tree(result, tmp_path, "work.f90"), "middle")


def test_a_simply_contiguous_section_is_handed_over_as_it_stands(tmp_path):
    # Colons, a triplet without a stride and single indices: no compiler copies such a section of a
    # contiguous array, so the dummy it is handed to can still be declared CONTIGUOUS.
    result, text = prepared(tmp_path, "call middle(a(:, 2:5))\n  call middle(a(:, 2:2))")
    assert [(row["procedure"], row["dummy"], row["contiguous"]) for row in result["copies"]] == [
        ("work::middle", "y", True)]
    assert "fort_copy" not in text


def test_dummies_that_hand_on_to_such_dummies_are_declared_contiguous_with_them(tmp_path):
    result, text = prepared(tmp_path, "call top(a)", more=TOP, procedures=("work::scale", "work::middle", "work::top"))
    assert [(row["procedure"], row["dummy"], row["contiguous"]) for row in result["copies"]] == [
        ("work::middle", "y", True), ("work::top", "z", True)]
    assert "CONTIGUOUS" in procedure(text, "top")
    assert "CONTIGUOUS" in procedure(text, "middle")


def test_a_call_whose_caller_is_handed_a_strided_section_manages_a_temporary(tmp_path):
    result, text = prepared(tmp_path, "call middle(a)\n  call middle(a(1:10:2, :))")
    refused, call = sorted(result["copies"], key=lambda row: "callees" in row)
    # A section with a stride is no contiguous array: middle's dummy stays as it is, and its call gets a
    # temporary that the domain knows, in place of the copy that it would hand scale.
    assert refused == {"procedure": "work::middle", "dummy": "y", "contiguous": False,
                       "reason": "$program::main hands it a(1 : 10 : 2, :), which need not be contiguous",
                       "source": str(tmp_path / "work.f90")}
    assert {key: call[key] for key in ("procedure", "callees", "text", "arrays", "temporaries", "statements")} == {
        "procedure": "work::middle", "callees": ["work::scale"], "text": "CALL scale(y)", "arrays": ["y"],
        "temporaries": True, "statements": 1}
    middle = procedure(text, "middle")
    assert "CONTIGUOUS" not in middle
    assert TEMPORARY in middle
    # The call brings the array back and hands it to the host: one more place where arrays travel.
    assert [(row["procedure"], row["text"], row["arrays"], row["calls"], row["access"]) for row in result["audit"]] \
        == [("work::middle", "CALL scale(y)", ["y"], ["work::scale"], "arrays")]
    # The temporary is allocatable: the call hands it over as it is.
    assert "_gfortran_internal_pack" not in body(compiled_tree(result, tmp_path, "work.f90"), "middle")


def test_each_call_of_one_text_gets_a_temporary_of_its_own(tmp_path):
    twice = WORK.replace("    call scale(y)\n", "    call scale(y)\n    call scale(y)\n")
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "work.f90").write_text(twice.format(more=""))
    (tmp_path / "main.f90").write_text(MAIN.format(calls="call middle(a(1:10:2, :))"))
    project = ResidentProject((tmp_path / "work.f90", tmp_path / "main.f90"), Selection(("work::scale", "work::middle")))
    result = prepare(project, tmp_path / "prepared", fortran=required_fortran())
    middle = procedure((tmp_path / "prepared/sources/work.f90").read_text(), "middle")
    assert [row["statements"] for row in result["copies"] if "callees" in row] == [2]
    assert middle.count("    block\n") == 2
    assert middle.index("call scale(fort_copy") < middle.rindex("call scale(fort_copy")


def test_a_dummy_that_hands_on_to_one_that_cannot_be_contiguous_is_not_declared_either(tmp_path):
    result, text = prepared(tmp_path, "call top(a)\n  call top(a(1:10:2, :))", more=TOP,
                            procedures=("work::scale", "work::middle", "work::top"))
    assert [(row["procedure"], row["text"]) for row in result["copies"] if "callees" in row] == [
        ("work::middle", "CALL scale(y)")]
    assert [(row["procedure"], row["dummy"], row["reason"]) for row in result["copies"] if "dummy" in row] == [
        ("work::middle", "y", "a call hands it a dummy that cannot be declared CONTIGUOUS")]
    assert "CONTIGUOUS" not in procedure(text, "top")
    assert TEMPORARY in procedure(text, "middle")


def test_calls_that_may_come_unseen_keep_a_dummy_as_it_is(tmp_path):
    # A procedure pointer may call middle with anything: its dummy cannot say what every call hands it.
    more = """  subroutine through(w)
    real(8), intent(inout) :: w(-1:, -1:)
    procedure(middle), pointer :: step
    step => middle
    call step(w)
  end subroutine"""
    result, text = prepared(tmp_path, "call middle(a)", more=more,
                            procedures=("work::scale", "work::middle", "work::through"))
    refused = next(row for row in result["copies"] if "dummy" in row)
    assert refused["contiguous"] is False
    assert refused["reason"].startswith("middle stands where calls may come through it unseen")
    assert TEMPORARY in procedure(text, "middle")


def test_what_a_temporary_takes_and_gives_back_follows_the_dummy(tmp_path):
    # A pointer may point at a section with a stride, and cannot be declared CONTIGUOUS: the calls that hand
    # it to procedures with entries manage temporaries. One that only reads gets none back, one that only
    # defines it takes none in, and the call of a one-line IF becomes an IF construct.
    more = """  subroutine reader(x, total)
    real(8), intent(in) :: x(12, *)
    real(8), intent(out) :: total
    integer :: i, j
    total = 0
    do j = 1, 6
      do i = 1, 12
        total = total + x(i, j)
      end do
    end do
  end subroutine
  subroutine filler(x)
    real(8), contiguous, intent(out) :: x(:, :)
    integer :: i, j
    do j = 1, size(x, 2)
      do i = 1, size(x, 1)
        x(i, j) = i + j
      end do
    end do
  end subroutine
  subroutine pointed(flag)
    logical, intent(in) :: flag
    real(8) :: total
    call reader(shared, total)
    if (flag) call filler(shared)
  end subroutine"""
    result, text = prepared(tmp_path, "shared => a(:, 1:10:2)\n  call pointed(.true.)", more=more,
                            procedures=("work::reader", "work::filler", "work::pointed"))
    assert [(row["text"], row["arrays"]) for row in result["copies"]] == [
        ("CALL reader(shared, total)", ["shared"]), ("IF (flag) CALL filler(shared)", ["shared"])]
    pointed = procedure(text, "pointed")
    read = pointed[:pointed.index("if (flag) then")]
    # The call holds on to the pointer's target: the callee may point the pointer elsewhere.
    assert read.index("fort_copy1_target => shared") < read.index("allocate(fort_copy1, source=fort_copy1_target)") \
        < read.index("call reader(fort_copy1, total)") < read.index("call resident%release(fort_copy1)") \
        < read.index("deallocate(fort_copy1)")
    assert "= fort_copy1\n" not in read
    defined = pointed[pointed.index("if (flag) then"):]
    assert "call resident%observe(resident%held(fort_copy2_target))" not in defined
    assert defined.index("allocate(fort_copy2, mold=fort_copy2_target)") < defined.index("call filler(fort_copy2)") \
        < defined.index("fort_copy2_target = fort_copy2") < defined.index("      end block\n    end if\n")
    compiled_tree(result, tmp_path, "work.f90")


def test_a_section_that_a_procedure_with_entries_only_reads_is_copied_and_released(tmp_path):
    # The copy of a section stands at an address the domain would keep a registration of after it is freed,
    # and the next copy of another section may stand there again. One the callee may change makes the stay
    # end before the call already, and one handed to a procedure without entries is not bound at all.
    more = """  subroutine reader(x, total)
    real(8), intent(in) :: x(6, *)
    real(8), intent(out) :: total
    integer :: i, j
    total = 0
    do j = 1, 6
      do i = 1, 6
        total = total + x(i, j)
      end do
    end do
  end subroutine
  subroutine quiet(x)
    real(8), intent(in) :: x(6, *)
    print *, x(1, 1)
  end subroutine
  subroutine sections(w)
    real(8), contiguous, intent(inout) :: w(-1:, -1:)
    real(8) :: total
    call reader(w(1:11:2, :), total)
    call quiet(w(1:11:2, :))
    call scale(w(1:11:2, :))
  end subroutine"""
    result, text = prepared(tmp_path, "call sections(a)", more=more,
                            procedures=("work::scale", "work::reader", "work::quiet", "work::sections"))
    assert [(row["text"], row["arrays"], row.get("temporaries")) for row in result["copies"]] == [
        ("CALL reader(w(1 : 11 : 2, :), total)", ["w(1 : 11 : 2, :)"], True)]
    sections = procedure(text, "sections")
    assert "REAL(KIND = KIND(w)), ALLOCATABLE, TARGET :: fort_copy1(:, :)" in sections
    copied = sections[sections.index("allocate(fort_copy1, source=w(1 : 11 : 2, :))"):]
    assert copied.index("call reader(fort_copy1, total)") < copied.index("call resident%release(fort_copy1)")
    # The audit sees the array used at the call and brings it back there; the call does not ask again.
    assert "resident%held(w(1 : 11 : 2, :))" not in sections
    assert [(row["text"], row["access"]) for row in result["audit"] if row["procedure"] == "work::sections"] == [
        ("CALL reader(w(1 : 11 : 2, :), total)", "arrays"), ("CALL quiet(w(1 : 11 : 2, :))", "arrays"),
        ("CALL scale(w(1 : 11 : 2, :))", "leave")]
    assert "call quiet(w(1:11:2, :))" in sections
    assert "call scale(w(1:11:2, :))" in sections


def test_where_no_temporary_can_stand_in_the_stay_ends_before_the_statement(tmp_path):
    more = """  real(8) function total_of(x)
    real(8), contiguous, intent(in) :: x(:, :)
    integer :: i, j
    total_of = 0
    do j = 1, size(x, 2)
      do i = 1, size(x, 1)
        total_of = total_of + x(i, j)
      end do
    end do
  end function
  subroutine either(v, o)
    real(8), intent(inout) :: v(-1:, -1:)
    real(8), optional, intent(inout) :: o(-1:, -1:)
    real(8) :: s
    s = total_of(v)
    if (present(o)) call scale(o)
  end subroutine"""
    result, text = prepared(tmp_path, "call either(a(1:10:2, :), a(1:10:2, :))", more=more,
                            procedures=("work::scale", "work::total_of", "work::either"))
    assert [(row["text"], row["leave"]) for row in result["copies"] if "leave" in row] == [
        ("s = total_of(v)", "a function reference hands them"), ("IF (PRESENT(o)) CALL scale(o)", "o may be absent")]
    either = procedure(text, "either")
    ending = "if (resident%active) call resident%end_epoch()\n    end block\n"
    assert either.index(ending) < either.index("s = total_of(v)") < either.rindex(ending) \
        < either.index("if (present(o)) call scale(o)")
    assert [(row["text"], row["access"]) for row in result["audit"]] == [
        ("s = total_of(v)", "leave"), ("IF (PRESENT(o)) CALL scale(o)", "leave")]


def test_calls_that_hand_contiguous_arrays_or_procedures_on_the_host_are_left_as_they_are(tmp_path):
    # An allocatable array is handed over as it is, a CONTIGUOUS dummy too, and a procedure that is not
    # selected runs on the host: the audit gives the array to the host around its call.
    more = """  subroutine report(r)
    real(8), contiguous, intent(in) :: r(:, :)
    print *, sum(r)
  end subroutine
  subroutine plain(y)
    real(8), contiguous, intent(inout) :: y(-1:, -1:)
    call scale(y)
  end subroutine
  subroutine host(y)
    real(8), intent(inout) :: y(-1:, -1:)
    call report(y)
  end subroutine"""
    result, text = prepared(tmp_path, "call scale(a)\n  call plain(a)\n  call host(a(1:10:2, :))", more=more,
                            procedures=("work::scale", "work::plain", "work::host"), follow=False)
    assert result["copies"] == []
    assert "fort_copy" not in text
    assert [(row["text"], row["arrays"], row["access"]) for row in result["audit"]] == [
        ("CALL report(y)", ["y"], "arrays")]
