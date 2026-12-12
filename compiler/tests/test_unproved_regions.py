"""
An unproved region is a proof failure with its reason; invalid source is a
semantic error.
"""

from textwrap import dedent

import pytest

from compiler.analysis import ParallelizationError, build_execution_plan
from compiler.ir import CompilationError
from compiler.tests.test_language import lower


def test_conflict_is_rejected_with_a_witness(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            do i=1,n
            a(i)=1
            enddo
            do i=2,n
            a(i)=a(i-1)+1
            enddo
            do i=1,n
            a(i)=a(i)*2
            enddo"""),
    )
    with pytest.raises(ParallelizationError, match="RAW") as error:
        build_execution_plan(function)
    assert error.value.witness
    assert not error.value.conservative


def test_initialized_recurrence_with_scalar_liveout_is_a_proof_failure(
    tmp_path,
):
    function = lower(
        tmp_path,
        dedent("""\
            t=0
            do i=1,n
            t=t+a(i)
            enddo
            a(1)=t"""),
        "real(knd)::t",
    )
    with pytest.raises(ParallelizationError):
        build_execution_plan(function)


def test_uninitialized_recurrence_is_a_semantic_error(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            do i=1,n
            t=t+a(i)
            enddo"""),
        "real(knd)::t",
    )
    with pytest.raises(CompilationError, match="read before") as error:
        build_execution_plan(function)
    assert not isinstance(error.value, ParallelizationError)


def test_possibly_empty_loop_does_not_define_liveout(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            do i=1,n
            t=1
            enddo
            a(1)=t"""),
        "real(knd)::t",
    )
    with pytest.raises(
        CompilationError, match="read before definition"
    ) as error:
        build_execution_plan(function)
    assert not isinstance(error.value, ParallelizationError)


def test_known_nonempty_loop_defines_liveout_and_is_a_proof_failure(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            do i=1,3
            t=1
            enddo
            a(1)=t"""),
        "real(knd)::t",
    )
    with pytest.raises(ParallelizationError):
        build_execution_plan(function)


def test_zero_stride_expression_is_refused_where_it_is_lowered(tmp_path):
    with pytest.raises(
        CompilationError, match="loop stride must not be zero"
    ) as error:
        lower(
            tmp_path,
            dedent("""\
                do i=1,n,2-2
                a(i)=1
                enddo"""),
        )
    assert not isinstance(error.value, ParallelizationError)


def test_conservative_nonaffine_proof_is_reported(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            do i=1,n
            a(i)=src(index(i))
            enddo"""),
        "real(knd),intent(in)::src(:)\ninteger,intent(in)::index(:)",
        "a,n,src,index",
    )
    assert build_execution_plan(function).regions[0].report.conservative


def test_internal_failures_are_not_proof_failures(tmp_path, monkeypatch):
    from compiler.analysis import planning

    function = lower(
        tmp_path,
        dedent("""\
            do i=1,n
            a(i)=i
            enddo"""),
    )

    def fail(*args, **kwargs):
        raise RuntimeError("internal proof failure")

    monkeypatch.setattr(planning, "prove_region", fail)
    with pytest.raises(RuntimeError, match="internal proof failure"):
        build_execution_plan(function)
