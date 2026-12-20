"""
Host code that selected routines call, at run time: it finds its arrays where
its statements stand.
"""

import os
import subprocess

import pytest

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.cuda

# clear is host code that step calls with a part of the array the entries keep,
# and with all of it as a section.
SWEEPS = RESIDENT / "followed/sweeps/sweeps.f90"

MAIN = RESIDENT / "followed/sweeps/sweeping.f90"


def test_part_of_kept_array_that_followed_host_code_changes_is_hosts_for_call(
    tmp_path,
    resident_builder,
):
    module, source = SWEEPS, MAIN
    project = ResidentProject(
        (module, source), Selection(("sweeps::step", "sweeps::relax"))
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )

    # The main program runs in the stay it enters, and is looked at like a
    # followed routine.
    assert prepared["followed"] == ["$program::sweeping", "sweeps::clear"]

    # The routine asks for the array it is handed where its statements stand,
    # so nothing can be held for the host across the call that gives it a part:
    # the array comes up to date before the call and is the host's after it.
    # All of the array, written as a section, is handed on like the array.
    found = {
        finding["text"]: finding["access"]
        for finding in prepared["audit"]
        if finding["procedure"] == "sweeps::step"
    }
    assert found == {"CALL clear(a(1 : 2), 0.5D0)": "arrays"}

    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="sweeping",
        programs={"sweeping": source},
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    values, trace = run("sweeping", FORT_RUNTIME_TRACE="1")
    assert values == run("sweeping-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        > 0
    )


# A field of several components: one routine takes a component at a time,
# another all of them, and host code reads all of them where only some may be
# kept.
COMPONENTS = RESIDENT / "followed/components/components.f90"

FIELDS = RESIDENT / "followed/components/fields.f90"


def test_array_that_is_bound_whole_and_part_by_part_is_kept_as_it_was_bound_last(
    tmp_path,
    resident_builder,
):
    module, source = COMPONENTS, FIELDS
    project = ResidentProject(
        (module, source),
        Selection(
            ("components::step", "components::smooth", "components::scale")
        ),
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )
    summary = prepared["selection"]
    assert summary["rejected"] == []
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="fields",
        programs={"fields": source},
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    values, trace = run("fields", FORT_RUNTIME_TRACE="1")

    # The sum that host code prints in every step is of all components, of which
    # the last smoothing kept one.
    assert values == run("fields-native")[0]

    # Every nest ran on the device: four smoothings and a scaling in each of the
    # two steps.
    # The mask is not allocated, and one element stands for it.
    launches = sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace.splitlines()
    )
    assert launches == 2 * 5

    # Each of the two places said once that it took the array from the other.
    assert (
        trace.count(
            "Resident array is kept on the device anew as it is bound at components::smooth::a"
        )
        == 1
    )
    assert (
        trace.count(
            "Resident array is kept on the device anew as it is bound at components::scale::c"
        )
        == 1
    )
    assert "cannot be kept" not in trace


# raise keeps the element fields of the gases on the device.
# The host loops that follow call routines that reach those fields on their own:
# sum_rates calls a function of its module, and the loops of buoyancy call
# routines that name the gases through a USE of their own, one of which changes
# a field.
GASES = RESIDENT / "followed/forces/forces.f90"

BUOYANT = RESIDENT / "followed/forces/buoyant.f90"


def test_host_code_finds_kept_element_fields_that_routines_it_calls_reach(
    tmp_path,
    resident_builder,
):
    module, source = GASES, BUOYANT
    project = ResidentProject(
        (module, source),
        Selection(
            (
                "gases::raise",
                "gases::sum_rates",
                "forces::buoyancy",
                "forces::buoyancy::apply",
                "forces::buoyancy::damp",
            )
        ),
    )
    prepared = prepare(
        project, tmp_path / "prepared", fortran=resident_builder.get_fortran()
    )

    # The loop of raise is the one entry: the other loops print, and stay.
    assert prepared["selection"]["entries"] == 1
    binaries = resident_builder(
        prepared,
        tmp_path / "built",
        name="buoyant",
        programs={"buoyant": source},
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    values, trace = run("buoyant", FORT_RUNTIME_TRACE="1")
    assert values == run("buoyant-native")[0]

    # Each host loop reads the fields as the device raised them: the sums of
    # theta, then the rates.
    # The field that halve changes is the host's, so the second raise starts
    # from the halved values.
    assert values.split() == [
        *["6021.00"] * 4,
        "72.00",
        *["2.00", "2.50", "3.00"],
    ]

    # Both calls of raise ran on the device.
    launches = sum(
        line.startswith(("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel "))
        for line in trace.splitlines()
    )
    assert launches == 2
