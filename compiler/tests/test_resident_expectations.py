"""What a preparation yields is compared with what an application records of it."""
import json
import shutil
from pathlib import Path

import pytest

from compiler.resident.application import load, prepare
from compiler.resident.expectations import compare, reasons_of, statements_of, yield_of
from compiler.tests.resident_application_support import fortran_compiler, required_fortran

ROOT = Path(__file__).resolve().parents[2]


def package(*entries):
    # An entry of the walls runs one loop inside its parallel ones, in each of two regions.
    return {"entries": [{"region": {"procedure": procedure, "source_loop_spans": [[1, 2]] * nests},
                         "entry": {"region_execution": [{"sequential_loops": int(procedure.endswith("walls"))}] * 2}}
                        for procedure, nests in entries]}


def rejected(procedure, reason, **flags):
    return {"procedure": procedure, "reason": reason, **flags}


def test_a_yield_counts_nests_by_procedure_and_names_the_statements_that_leave_the_device():
    selections = [{"rejected": [rejected("m::step", "/tmp/build/fort_inline_1.f90:12: Cannot parallelize"),
                                rejected("m::step", "unsupported inline numerical statement: Exit_Stmt", leave=True)]}]
    audit = [{"procedure": "m::step", "text": "CALL  finish(a)", "access": "leave"},
             {"procedure": "m::step", "text": "CALL show(a)", "access": "arrays"},
             {"procedure": "m::walls", "text": "CALL peek", "access": "publish"}]
    found = yield_of([package(("m::step", 2), ("m::step", 1), ("m::walls", 1))], selections, audit)
    assert found == {"compiled": {"step": 3, "walls": 1}, "host": {"step": 2}, "sequential": {"walls": 2},
                     "accesses": {"step": 1},
                     "leaves": ["step: (a loop nest)", "step: CALL finish(a)"], "publishes": ["walls: CALL peek"]}
    # A procedure goes by its name within its module, which it may leave for another.
    assert yield_of([package(("other::step", 3), ("m::walls", 1))], [], [])["compiled"] == found["compiled"]
    assert statements_of(audit) == {"step": ["CALL show(a)"]}
    # The reasons go without the files they were found in.
    assert reasons_of(selections) == {"step": ["Cannot parallelize", "unsupported inline numerical statement: Exit_Stmt"]}


def test_fewer_nests_on_the_device_or_a_new_way_off_it_is_worse_and_the_reverse_is_better():
    expected = {"compiled": {"m::step": 3, "m::walls": 1, "m::moved": 2}, "host": {"m::step": 1},
                "sequential": {"m::walls": 2},
                "accesses": {"m::step": 1, "m::walls": 2}, "leaves": ["m::step: CALL finish(a)"], "publishes": []}
    found = {"compiled": {"m::step": 2, "m::walls": 2}, "host": {"m::step": 2}, "sequential": {"m::step": 2, "m::walls": 1},
             "accesses": {"m::step": 4, "m::walls": 1},
             "leaves": ["m::walls: IF (masked) CALL correct(a)"], "publishes": ["m::step: CALL peek"]}
    worse, better = compare(expected, found, {"m::step": ["unsupported inline numerical statement: Exit_Stmt"]},
                            {"m::step": ["CALL show(a)", "IF (kinds(1) == 3) THEN"]})
    assert worse == [
        "m::moved: entries cover 0 loop nests, 2 expected",
        "m::step: entries cover 2 loop nests, 3 expected, 2 stay on the host, 1 expected "
        "(unsupported inline numerical statement: Exit_Stmt)",
        "m::step: entries run 2 loops one iteration after another, 0 expected",
        "m::step: 4 host statements take arrays from the device, 1 expected"
        "\n      CALL show(a)\n      IF (kinds(1) == 3) THEN",
        "m::walls now ends the stay on the device at: IF (masked) CALL correct(a)",
        "m::step now brings every value back at: CALL peek"]
    assert better == ["m::walls: entries cover 2 loop nests and 0 stay on the host, 1 and 0 expected",
                      "m::walls: entries run 1 loops one iteration after another, 2 expected",
                      "m::walls: 1 host statements take arrays from the device, 2 expected",
                      "m::step no longer ends the stay on the device at: CALL finish(a)"]
    assert compare(expected, expected, {}) == ([], [])


@pytest.mark.skipif(fortran_compiler() is None, reason="GNU Fortran is required for preprocessing")
def test_a_preparation_that_yields_less_than_the_application_records_stops_with_what_differs(tmp_path, capsys):
    shutil.copytree(ROOT / "benchmarks/cdu", tmp_path / "cdu")
    description = tmp_path / "cdu/cdu.toml"
    description.write_text(description.read_text().replace('program = "src/main.f90"\n',
                                                           'program = "src/main.f90"\nexpected = "expected.json"\n'))
    application = load(description)
    record = tmp_path / "cdu/expected.json"
    with pytest.raises(ValueError, match="records nothing for variant default"):
        prepare(application, {}, tmp_path / "unrecorded", variant="default", fortran=required_fortran())
    prepare(application, {}, tmp_path / "recorded", variant="default", fortran=required_fortran(), record=True)
    recorded = json.loads(record.read_text())
    found = recorded["variants"]["default"]
    assert sum(found["compiled"].values()) >= 4
    assert found["host"] == {}
    # The same preparation yields what was recorded.
    prepare(application, {}, tmp_path / "same", variant="default", fortran=required_fortran())
    # A record of more is not met, one of less is surpassed.
    procedure = next(iter(found["compiled"]))
    nests = found["compiled"][procedure]
    found["compiled"][procedure] = nests + 1
    found["leaves"] = []
    record.write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match="yields less than expected.json records") as failure:
        prepare(application, {}, tmp_path / "less", variant="default", fortran=required_fortran())
    assert f"{procedure}: entries cover {nests} loop nests, {nests + 1} expected" in str(failure.value)
    assert "--record-expected" in str(failure.value)
    # What was prepared is there to look at.
    assert (tmp_path / "less/prepared.json").is_file()
    found["compiled"][procedure] = nests - 1
    record.write_text(json.dumps(recorded))
    capsys.readouterr()
    prepare(application, {}, tmp_path / "more", variant="default", fortran=required_fortran())
    assert f"Better than recorded: {procedure}: entries cover {nests} loop nests" in capsys.readouterr().out


def test_a_record_is_written_only_where_the_description_names_one(tmp_path):
    application = load(ROOT / "benchmarks/cdu/cdu.toml")
    with pytest.raises(ValueError, match="names no record"):
        prepare(application, {}, tmp_path / "build", variant="default", fortran="gfortran", record=True)
    assert not (tmp_path / "build").exists()
