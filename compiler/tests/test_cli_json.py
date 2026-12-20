"""
The public CLI exposes authoritative generation results without IR imports.
"""

import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.entry_report_support import assert_gpu_entry_report

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = {
    "shared_entry.cu",
    "shared_interface.f90",
    "scoped-runtime.json",
    "common_functions.cuh",
}


class CompileRun(NamedTuple):
    """What one run of the command line with `--json` gave."""

    result: subprocess.CompletedProcess

    # The record the command printed.
    report: dict

    # The directory the command was told to write its files to.
    output: Path


def compile_report(tmp_path, body, *arguments, entry="advance"):
    source = tmp_path / "input.f90"
    source.write_text(
        dedent("""\
            module ordinary
            contains
            subroutine {entry}(a,b,n,m)
            real(8),intent(inout)::a(:,:),b(:,:)
            integer,intent(in)::n,m
            integer::i,j
            real(8)::temporary
            {body}
            end subroutine
            end module
            """).format(entry=entry, body=body)
    )
    output = tmp_path / "generated"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "compiler",
            "--input",
            str(source),
            "--kernel",
            entry,
            "--output-dir",
            str(output),
            "--json",
            *arguments,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return CompileRun(result, json.loads(result.stdout), output)


def test_json_generation_preserves_ordered_dependences_and_verbose_stderr(
    tmp_path,
):
    result, report, output = compile_report(
        tmp_path,
        """
do j=1,m
  do i=1,n
    b(i,j)=a(i,j)*2.0_8
  enddo
enddo
do j=1,m
  do i=2,n
    a(i,j)=b(i-1,j)+3.0_8
  enddo
enddo
""",
        "--verbose",
    )
    assert result.returncode == 0, result.stderr
    assert report["supported"]
    assert report["reason"] is None
    assert report["parallel_regions"] == 2
    assert report["kernel"] == "advance"
    assert set(report["outputs"]) >= OUTPUTS
    assert {path.name for path in output.iterdir()} == set(report["outputs"])
    assert_gpu_entry_report(report)
    assert "generated_cpp_impl.cpp" not in report["outputs"]
    assert "offload" not in report
    assert report["execution_plan"].count("parallel legality PROVEN") == 2
    graph = report["scoped"]["graph_execution"]
    assert graph["runtime_api"] == "fort_scope_graph_enqueue_v1"
    assert [group["regions"] for group in graph["groups"]] == [[0], [1]]
    assert "Normalized IR:" in result.stderr
    assert report["execution_plan"] in result.stderr


def test_json_generation_reports_conditional_and_imperfect_regions(tmp_path):
    result, report, _ = compile_report(
        tmp_path,
        """
if(n>1) then
  do j=1,m
    temporary=a(1,j)
    do i=2,n
      if(a(i,j)>0.0_8) then
        b(i,j)=a(i,j)+temporary
      else
        b(i,j)=temporary
      endif
    enddo
    b(1,j)=temporary
  enddo
else
  do j=1,m
    b(1,j)=a(1,j)
  enddo
endif
""",
    )
    assert result.returncode == 0, result.stderr
    assert report["parallel_regions"] == 2
    assert "host conditional" in report["execution_plan"]
    assert "sequential loops: 1" in report["execution_plan"]
    regions = report["scoped"]["region_execution"]
    assert [r["sequential_loops"] for r in regions] == [1, 0]


def test_real_sum_checks_numerical_environment_and_uses_host_thread_budget(
    tmp_path,
):
    result, _, output = compile_report(
        tmp_path,
        dedent("""\
            do j=1,m
              b(1,j)=sum(a(1:3,j))
            enddo"""),
        "--host-threads",
        "7",
    )
    assert result.returncode == 0, result.stderr
    cuda = (output / "shared_entry.cu").read_text()
    assert "if (!fort_runtime::numerical_environment_supported())" in cuda
    assert "#pragma omp parallel num_threads(7)" in cuda


@pytest.mark.parametrize(
    ("entry", "body", "reason", "arguments"),
    [
        (
            "advance",
            "a(1,1)=b(1,1)+1.0_8",
            "Host thread budget must be positive",
            ("--host-threads", "0"),
        ),
        (
            "advance",
            dedent("""\
                do i=2,n
                a(i,1)=a(i-1,1)
                enddo"""),
            "RAW",
            (),
        ),
        (
            "advance",
            dedent("""\
                do i=1,n
                a(i,1)=2.0_8
                enddo"""),
            "conflicts",
            ("--common-header", "shared_entry.cu"),
        ),
        (
            "advance",
            dedent("""\
                b(1,1)=1.0_8
                if(b(1,1)>0.0_8) then
                do i=1,3
                a(i+n,1)=a(i,1)
                enddo
                endif"""),
            "reads the array 'b'",
            (),
        ),
    ],
)
def test_json_rejection_does_not_publish_or_replace_outputs(
    tmp_path, entry, body, reason, arguments
):
    output = tmp_path / "generated"
    output.mkdir()
    before = {filename: "existing " + filename for filename in OUTPUTS}
    for filename, text in before.items():
        (output / filename).write_text(text)
    result, report, _ = compile_report(tmp_path, body, *arguments, entry=entry)
    assert result.returncode == 1
    assert result.stderr == f"error: {report['reason']}\n"
    assert report["supported"] is False
    assert reason in report["reason"]
    assert report["outputs"] == []
    assert {path.name: path.read_text() for path in output.iterdir()} == before


def test_json_generation_distinguishes_valid_host_only_entry(tmp_path):
    result, report, _ = compile_report(tmp_path, "a(1,1)=b(1,1)+1.0_8")
    assert result.returncode == 0, result.stderr
    assert report["supported"]
    assert report["parallel_regions"] == 0
