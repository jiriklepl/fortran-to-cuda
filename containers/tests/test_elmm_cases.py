"""Check case selection and the outputs every run is compared on."""

import sys
from pathlib import Path

import pytest

CONTAINERS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CONTAINERS)]
import elmm_cases as cases  # noqa: E402


def test_channel_case_preserves_duration_and_original_inputs(tmp_path):
    from configuration import prepare_config  # noqa: E402

    upstream = tmp_path / "elmm/examples/channel"
    upstream.mkdir(parents=True)
    (upstream / "main.conf").write_text("! upstream method\n4\n")
    (upstream / "time_stepping.conf").write_text(
        "time_stepping(\n end_time = 50,\n)\n"
    )
    (upstream / "profile.dat").write_bytes(b"unchanged auxiliary input\n")
    before = {path.name: path.read_bytes() for path in upstream.iterdir()}
    source = cases.select_configuration({"elmm": tmp_path / "elmm"}, "channel")
    configuration = prepare_config(source, tmp_path / "snapshot")
    assert source == upstream
    assert configuration["advection_method"] == 4
    assert configuration["expected_max_steps"] is None
    assert "max_number_of_time_steps" not in configuration["overrides"]
    assert (tmp_path / "snapshot/time_stepping.conf").read_bytes() == before[
        "time_stepping.conf"
    ]
    assert (tmp_path / "snapshot/profile.dat").read_bytes() == before[
        "profile.dat"
    ]
    assert {
        path.name: path.read_bytes() for path in upstream.iterdir()
    } == before
    capped = prepare_config(source, tmp_path / "capped", steps=50)
    assert capped["expected_max_steps"] == 50
    assert capped["overrides"]["max_number_of_time_steps"] == 50


@pytest.mark.parametrize("case", cases.CASE_NAMES)
def test_custom_configuration_is_used_as_given(tmp_path, case):
    source = tmp_path / "my custom & configuration"
    source.mkdir()
    (source / "main.conf").write_text("6\n")
    assert cases.select_configuration({}, case, source) == source
    assert cases.select_configuration({}, case, source / "main.conf") == source


def test_channel_simple_and_sphere_cases_are_those_kept_with_containers():
    assert (
        cases.select_configuration({}, "channel-simple")
        == CONTAINERS / "cases/channel-simple"
    )
    assert (
        cases.select_configuration({}, "sphere") == CONTAINERS / "cases/sphere"
    )


def test_sphere_is_case_of_cut_cells_elmm_and_of_no_other():
    assert cases.default_case("cut-cells") == "sphere"
    assert (
        cases.default_case("master")
        == cases.default_case("dev")
        == "channel-simple"
    )
    cases.check_case("sphere", "cut-cells")
    for case in ("channel-simple", "channel"):
        for elmm in ("master", "dev", "cut-cells"):
            cases.check_case(case, elmm)
    for elmm in ("master", "dev"):
        with pytest.raises(ValueError, match="only with --elmm cut-cells"):
            cases.check_case("sphere", elmm)


def test_sphere_case_gives_body_that_its_description_builds_in():
    sphere = CONTAINERS / "cases/sphere"
    # The source the description adds reads this file; ELMM itself reads the cut-cell options.
    assert "&sphere" in (sphere / "sphere.conf").read_text()
    assert "enable_momentum_cut_cells = T" in (sphere / "cmd.conf").read_text()
    description = CONTAINERS.parent / "benchmarks/elmm/cut-cells.toml"
    assert "sources/sphere.f90" in description.read_text()
    assert (
        "namelist /sphere/"
        in (description.parent / "sources/sphere.f90").read_text()
    )


def test_unknown_case_and_missing_configuration_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unsupported ELMM case"):
        cases.select_configuration({}, "unknown")
    source = tmp_path / "not-a-configuration"
    source.mkdir()
    with pytest.raises(ValueError, match="main.conf"):
        cases.select_configuration({}, "channel-simple", source)


def test_averaged_fields_are_required_when_native_emits_them(tmp_path):
    (tmp_path / "out.vtk").touch()
    (tmp_path / "avg.vtk").touch()
    reference = cases.read_outputs(tmp_path, lambda path: path.name)
    assert set(reference) == {"out.vtk", "avg.vtk"}
    (tmp_path / "avg.vtk").unlink()
    observed = cases.read_outputs(tmp_path, lambda path: path.name)
    with pytest.raises(ValueError, match="output files differ"):
        cases.compare_outputs(
            reference, observed, lambda *a, **kw: {"passed": True}
        )


def test_averaged_only_mismatch_fails_complete_output_validation():
    reference = {"out.vtk": 1.0, "avg.vtk": 2.0}
    observed = {"out.vtk": 1.0, "avg.vtk": 3.0}

    def compare(expected, actual, *, atol, rtol):
        assert (atol, rtol) == (1e-6, 1e-5)
        return {"passed": expected == actual}

    result = cases.compare_outputs(reference, observed, compare)
    assert not result["passed"]
    assert result["files"]["out.vtk"]["passed"]
    assert not result["files"]["avg.vtk"]["passed"]
