"""Small resident preparations for the ELMM comparison command."""

import json
from textwrap import dedent

from elmm_expectations import Expectation, check_expectations

SWEEP = Expectation("m::sweep", "m.f90", 1, 5, ("i", "j", "k"), "s")

SOURCE = """\
do k = 1, n
  do j = 1, n
    do i = 1, n
      s = max(s, abs(p-x(i,j,k)))
      x(i,j,k) = p
    end do
  end do
end do
"""


def write_sweep(folder, *, compiled):
    source = folder / "m.f90"
    source.write_text(SOURCE)
    place = {"source": str(source), "routine": "m::sweep", "line": 1}
    reduction = {**place, "variables": ["s"], "compiled": compiled}
    if not compiled:
        reduction["reason"] = "its nests were not exported"
    resident = folder / "resident"
    resident.mkdir()
    (resident / "prepared.json").write_text(
        json.dumps(
            {
                "sources": [{"original": str(source)}],
                "reductions": [{**place, "split": ["s"]}, reduction],
            }
        )
    )
    (folder / "packages.json").write_text("[]")


def test_split_without_compiled_reduction(tmp_path, capsys):
    write_sweep(tmp_path, compiled=False)
    assert not check_expectations(tmp_path, [SWEEP])
    report = capsys.readouterr().out
    assert "FAIL m::sweep (m.f90:1)" in report
    assert "observed split [s]" in report
    assert "not compiled: its nests were not exported" in report
    assert "missing or ambiguous update plan" in report


def write_plans(folder, *, sequential=False):
    """Two paths over source points, a combine step, then the update."""
    write_sweep(folder, compiled=True)
    rewritten = folder / "rewritten.f90"
    lines = []
    entries = []

    def add_entry(*parts):
        directory = folder / f"entry{len(entries)}"
        directory.mkdir()
        spans = []
        plan = []
        for i, (body, mapped) in enumerate(parts):
            first = len(lines) + 1
            lines.extend(body.splitlines())
            spans.append([first, len(lines)])
            plan.append(
                f"region {i}: auto schedule fastest-first [{mapped}], locality scores=()"
            )
        (directory / "compiler-report.json").write_text(
            json.dumps({"execution_plan": "\n".join(plan)})
        )
        entries.append(
            {
                "directory": str(directory),
                "entry_nests": {
                    "routine": "m::sweep",
                    "source": str(rewritten),
                    "source_loop_spans": spans,
                },
            }
        )

    def work(stride):
        inner = (
            "do fort_red1_v_i = 1, n"
            if sequential
            else "fort_red1_v_i = 0 + mod(fort_red1_o, fort_red1_n3) * fort_red1_s3"
        )
        return f"""do fort_red1_slot = 1, fort_red1_last
  do fort_red1_t = fort_red1_slot, fort_red1_total, {stride}
    fort_red1_o = fort_red1_t - 1
    {inner}
    fort_red1_v_j = fort_red1_l2 + mod(fort_red1_o, fort_red1_n2) * fort_red1_s2
    fort_red1_v_k = fort_red1_l1 + fort_red1_o * fort_red1_s1
    {"end do" if sequential else ""}
  end do
end do"""

    combine = """do fort_red1_slot = 1, fort_red1_last
  do fort_red1_t = fort_red1_slot, fort_red1_used, 256
    fort_red1_a1 = max(fort_red1_a1, fort_red1_p1(fort_red1_t))
  end do
end do"""
    add_entry((work(256), "fort_red1_slot"))
    add_entry((work(65536), "fort_red1_slot"), (combine, "fort_red1_slot"))
    lines.extend(
        ["else", "do k = 1, n", "! fort_red1_original", "end do", "end if"]
    )
    add_entry(
        (SOURCE.replace("      s = max(s, abs(p-x(i,j,k)))\n", ""), "i,j,k")
    )
    rewritten.write_text("\n".join(lines))
    (folder / "packages.json").write_text(json.dumps([{"entries": entries}]))


def test_partial_results_do_not_prove_point_mapping(tmp_path, capsys):
    write_plans(tmp_path, sequential=True)
    assert not check_expectations(tmp_path, [SWEEP])
    report = capsys.readouterr().out
    assert "reduction mapped [j,k]" in report
    assert "sequential source [i]" in report
    assert "update mapped [i,j,k]" in report


def test_repeated_colours_use_own_region_in_shared_entry(tmp_path, capsys):
    source = tmp_path / "m.f90"
    source.write_text(SOURCE * 2)
    resident = tmp_path / "resident"
    resident.mkdir()
    (resident / "prepared.json").write_text(
        json.dumps(
            {
                "sources": [{"original": str(source)}],
                "reductions": [],
            }
        )
    )
    entry = {
        "entry_nests": {
            "routine": "m::sweep",
            "source": str(source),
            "source_loop_spans": [[1, 8], [9, 16]],
        },
        "directory": str(tmp_path),
    }
    (tmp_path / "packages.json").write_text(json.dumps([{"entries": [entry]}]))
    (tmp_path / "compiler-report.json").write_text(
        json.dumps(
            {
                "execution_plan": dedent("""\
        region 0: auto schedule fastest-first [j,k], locality scores=()
        region 1: auto schedule fastest-first [i,j,k], locality scores=()
        """)
            }
        )
    )
    first = SWEEP._replace(reduction=None)
    second = first._replace(line=9, update=13)
    assert not check_expectations(tmp_path, [first, second])
    report = capsys.readouterr().out
    assert "FAIL m::sweep (m.f90:1)" in report
    assert "mapped [j,k], sequential source [i]" in report
    assert "PASS m::sweep (m.f90:9)" in report


def test_missing_update_report_does_not_hide_compiled_reduction(
    tmp_path, capsys
):
    write_plans(tmp_path)
    (tmp_path / "entry2/compiler-report.json").unlink()
    assert not check_expectations(tmp_path, [SWEEP])
    report = capsys.readouterr().out
    assert (
        "observed split [s], compiled [s], reduction mapped [i,j,k]" in report
    )
    assert "missing or ambiguous update plan" in report


def test_unrelated_original_marker_cannot_supply_reduction(tmp_path, capsys):
    write_plans(tmp_path)
    rewritten = tmp_path / "rewritten.f90"
    rewritten.write_text(
        rewritten.read_text().replace(
            "do k = 1, n\n! fort_red1_original",
            "! fort_red1_original\ndo k = 1, n",
        )
    )
    assert not check_expectations(tmp_path, [SWEEP])
    assert "missing or ambiguous reduction plan" in capsys.readouterr().out
