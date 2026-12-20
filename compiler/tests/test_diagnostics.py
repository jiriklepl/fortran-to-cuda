"""Rejected inputs must diagnose their origin before publishing any output."""

import re
from textwrap import dedent

import pytest

from compiler.driver.kernel_entry import compile_entry
from compiler.driver.options import CompilerOptions
from compiler.ir import CompilationError
from compiler.offload.config import OffloadConfig
from compiler.tests.cli_support import preserved_outputs, run_compiler

LOGICAL_CONDITION = ("if(n) a(1)=1.0_knd", "condition must be LOGICAL")
RAW_CONFLICT = (
    dedent("""\
        do i=2,n
         a(i)=a(i-1)
        enddo"""),
    "RAW",
)


def write_source(tmp_path, body):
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
    return source


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        LOGICAL_CONDITION,
        (
            dedent("""\
                do i=1,n,0
                 a(i)=1.0_knd
                enddo"""),
            "zero",
        ),
        RAW_CONFLICT,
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
def test_rejection_explains_source_location(tmp_path, body, reason):
    source = write_source(tmp_path, body)
    with pytest.raises(CompilationError) as error:
        compile_entry(
            source,
            "entry",
            options=CompilerOptions(),
            offload_config=OffloadConfig(),
        )
    message = str(error.value)
    assert reason in message
    location = rf"{re.escape(str(source))}:\d+"
    assert re.search(location, message)
    if reason in {"RAW", "WAW"}:
        assert "relation" in message
        assert "witness" in message
        assert re.search(rf"accesses at {location} and {location}", message)


@pytest.mark.parametrize(("body", "reason"), [LOGICAL_CONDITION, RAW_CONFLICT])
def test_rejection_keeps_existing_output_files(tmp_path, body, reason):
    source = write_source(tmp_path, body)
    output = tmp_path / "outputs"
    with preserved_outputs(output):
        result = run_compiler(
            "-i", source, "-k", "entry", "-o", output, timeout=30
        )
    assert result.returncode != 0
    assert reason in result.stderr
    assert re.search(rf"{re.escape(str(source))}:\d+", result.stderr)
    assert "Traceback" not in result.stderr
