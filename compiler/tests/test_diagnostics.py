"""Rejected inputs must diagnose their origin before publishing any output."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = (
    "generated_code.cu",
    "generated_cpp_impl.cpp",
    "generated_interface.f90",
    "common_functions.cuh",
)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("if(n) a(1)=1.0_knd", "condition must be LOGICAL"),
        (
            dedent("""\
                do i=1,n,0
                 a(i)=1.0_knd
                enddo"""),
            "zero",
        ),
        (
            dedent("""\
                do i=2,n
                 a(i)=a(i-1)
                enddo"""),
            "RAW",
        ),
        (
            dedent("""\
                do i=1,n
                 a(1)=1.0_knd
                enddo"""),
            "WAW",
        ),
        # The running sum is stored: a sum that nothing reads would be dropped,
        # and the loop with it.
        (
            dedent("""\
                s=0.0_knd
                do i=1,n
                 s=s+a(i)
                 a(i)=s
                enddo"""),
            "per-iteration definition",
        ),
        (
            dedent("""\
                do i=1,n
                 s=a(i)
                enddo
                t=s"""),
            "live after",
        ),
        (
            dedent("""\
                do i=1,n
                 a(i)=1.0_knd
                enddo
                t=i"""),
            "live after",
        ),
        (
            dedent("""\
                do j=1,n
                 do i=1,j
                 a(i)=1.0_knd
                 enddo
                enddo"""),
            "WAW",
        ),
    ],
)
def test_rejection_keeps_existing_output_files(tmp_path, body, reason):
    source = tmp_path / "unsafe.f90"
    source.write_text(
        dedent("""\
            ! kernels
            module unsafe_module
            integer, parameter :: knd=kind(1.0d0)
            contains
            ! kernel
            subroutine entry(a,n)
            real(knd), intent(inout) :: a(:)
            integer, intent(in) :: n
            integer :: i,j
            real(knd) :: s,t
            {body}
            end subroutine entry
            end module unsafe_module
            """).format(body=body)
    )
    output = tmp_path / "outputs"
    output.mkdir()
    before = {filename: f"keep existing {filename}\n" for filename in OUTPUTS}
    for filename, value in before.items():
        (output / filename).write_text(value)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "compiler",
            "-i",
            str(source),
            "-k",
            "entry",
            "-o",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode != 0
    assert reason in result.stderr
    assert f"{source}:" in result.stderr
    assert "Traceback" not in result.stderr
    if reason in {"RAW", "WAW"}:
        assert "relation" in result.stderr
        assert "witness" in result.stderr
        assert "accesses at" in result.stderr
    assert {path.name: path.read_text() for path in output.iterdir()} == before
