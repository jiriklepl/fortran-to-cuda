"""An allocatable array that one object of derived type holds is bound like any array."""
import re

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import required_fortran
from compiler.tests.resident_components_support import PROCEDURES, PROFILING


def prepared_text(directory, text):
    module = directory / "profiling.f90"
    module.write_text(text)
    prepared = prepare(ResidentProject((module,), (Selection("all", PROCEDURES),)), directory / "prepared",
                       fortran=required_fortran())
    return prepared, (directory / "prepared/sources/profiling.f90").read_text()


def procedure(text, name):
    return re.split(r"\nend (?:subroutine|function)", text[text.index(name):], maxsplit=1)[0]


def test_nests_bind_the_arrays_of_an_object_and_host_code_asks_for_them_by_where_they_stand(tmp_path):
    prepared, text = prepared_text(tmp_path, PROFILING)
    assert prepared["selections"][0]["rejected"] == []
    planes = procedure(text, "subroutine planes")
    # Each array is bound under the object's name, with its own bounds.
    for name in ("energy", "flux"):
        assert f"=resident%bind_real64(current%{name},lbound(current%{name}),.true., &\n" in planes
        assert f"          lbound(current%{name},1), &\n" in planes
    # The procedure bound to the type of the mean is handed the object. It asks for the array it reads by
    # the name it has there, and for the one it changes through its polymorphic dummy.
    assert prepared["followed"] == ["profiling::add"]
    add = procedure(text, "subroutine add")
    order = ["fort_host1 = allocated(profs%energy)", "fort_host2 = allocated(self%energy)",
             "if (fort_host1) call resident%observe([ &\n          resident%held(profs%energy)])",
             "if (fort_host2) call resident%host_modify([ &\n          resident%held(self%energy)])",
             "self%energy = self%energy + weight * profs%energy",
             "if (fort_host2) call resident%host_done([ &\n          resident%held(self%energy)])"]
    assert [add.index(item) for item in order] == sorted(add.index(item) for item in order)
    step = procedure(text, "subroutine step")
    # A function that is not looked into is handed the object whole: every array of it comes up to date.
    peak = step[step.index("call mean%add(current, dt)"):step.index("largest = max(largest, peak(current))")]
    for name in ("energy", "flux"):
        assert f"resident%held(current%{name})" in peak
    assert "host_modify" not in peak
    assert "publish" not in peak
    # An array of the same type and name in an object of a list is not one that entries bind here as such,
    # but may be one in memory: no access to one array covers it, so every value comes back.
    last = step[step.index("largest = max(largest, peak(current))"):]
    assert "if (resident%active) call resident%publish()\nruns(1)%profs%flux(1) = runs(1)%profs%flux(1) + dt" in last


def test_an_object_that_is_assigned_whole_gives_up_what_entries_keep_of_its_arrays(tmp_path):
    text = PROFILING.replace("runs(1)%profs%flux(1) = runs(1)%profs%flux(1) + dt\n",
                             "if (dt < 0) current = runs(1)%profs\n")
    prepared, text = prepared_text(tmp_path, text)
    finding = next(item for item in prepared["audit"] if "current = runs" in item["text"])
    assert (finding["access"], finding["arrays"]) == ("arrays", ["current%energy", "current%flux"])
    step = procedure(text, "subroutine step")
    # The assignment may allocate the arrays anew: the domain lets go of them first.
    assert "call resident%release_real(current%energy)" in step
    assert "call resident%release_real(current%flux)" in step
