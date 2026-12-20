"""
Addressing policy is independent of fusion and safe for legacy stage callers.
"""

from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.ir import CompilationError
from compiler.tests.cli_support import run_compiler
from compiler.tests.frontend_support import lower_language_entry as lower

OUTPUTS = (
    "generated_code.cu",
    "generated_cpp_impl.cpp",
    "generated_interface.f90",
    "common_functions.cuh",
)


class Policy(NamedTuple):
    """The options that choose the indexing, and the indexing they choose."""

    opt_level: int

    # None when the option is not given.
    indexing: str | None

    # "source" or "auto".
    expected: str


POLICIES = [
    Policy(0, None, "source"),
    Policy(1, None, "auto"),
    Policy(0, "source", "source"),
    Policy(0, "auto", "auto"),
    Policy(1, "source", "source"),
    Policy(1, "auto", "auto"),
]


@pytest.mark.parametrize(("opt_level", "indexing", "expected"), POLICIES)
def test_indexing_policy_defaults_and_explicit_overrides(
    tmp_path, opt_level, indexing, expected
):
    options = CompilerOptions(opt_level=opt_level, indexing=indexing)
    assert options.resolved_indexing == expected
    function = lower(
        tmp_path,
        dedent("""\
            do i=2,n
            a(i)=i
            enddo"""),
    )
    _, plan = prepare_function(function, options=options)
    addressing = plan.regions[0].addressing
    assert addressing is not None
    decisions = addressing.decisions
    assert decisions
    assert any(decision.mode == "wide" for decision in decisions) == (
        expected == "auto"
    )


@pytest.mark.parametrize("indexing", ["wide", "", 1])
def test_invalid_indexing_options_reject(indexing):
    with pytest.raises(
        CompilationError, match="indexing must be source or auto"
    ):
        CompilerOptions(indexing=indexing)


@pytest.mark.parametrize("existing", [False, True])
def test_invalid_cli_indexing_leaves_outputs_intact(tmp_path, existing):
    function = lower(
        tmp_path,
        dedent("""\
            do i=2,n
            a(i)=i
            enddo"""),
    )
    output = tmp_path / "generated"
    expected = (
        {filename: f"original {filename}" for filename in OUTPUTS}
        if existing
        else {}
    )
    if existing:
        output.mkdir()
        for filename, contents in expected.items():
            (output / filename).write_text(contents)
    result = run_compiler(
        "--input",
        function.source,
        "--kernel",
        "entry",
        "--output-dir",
        output,
        "--indexing",
        "unchecked",
        timeout=30,
    )
    assert result.returncode != 0
    assert "--indexing" in result.stderr
    assert (
        {path.name: path.read_text() for path in output.iterdir()}
        if output.exists()
        else {}
    ) == expected
