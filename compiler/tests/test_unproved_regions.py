"""
An unproved region is a proof failure with its reason; invalid source is a
semantic error.
"""

from textwrap import dedent

import pytest

from compiler.analysis import ParallelizationError, build_execution_plan
from compiler.ir import CompilationError
from compiler.tests.frontend_support import lower_language_entry as lower


def test_conflict_is_rejected_with_witness(tmp_path):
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


def test_initialized_recurrence_with_scalar_liveout_is_proof_failure(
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


def test_uninitialized_recurrence_is_semantic_error(tmp_path):
    function = lower(
        tmp_path,
        dedent("""\
            do i=1,n
            t=t+a(i)
            enddo"""),
        "real(knd)::t",
    )
    with pytest.raises(
        CompilationError, match="read before its per-iteration definition"
    ) as error:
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


def test_known_nonempty_loop_defines_liveout_and_is_proof_failure(tmp_path):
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
    (region,) = build_execution_plan(function).regions
    assert region.report.conservative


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


# A copy under an IF, independent only where `n` keeps the copies apart.
GUARDED_HALO_COPY = """\
{before}
if ({guard}) then
do i=1,3
a(i+n)=a(i)
enddo
endif"""


@pytest.mark.parametrize(
    ("before", "guard", "name"),
    [
        ("a(1)=2", "a(1)>1", "a"),
        ("k=n-1", "k>0", "k"),
    ],
)
def test_condition_behind_if_that_reads_what_may_change_is_refused(
    tmp_path, before, guard, name
):
    # The entry tests a region's condition at its start, so only where it can
    # evaluate the IF around the region there.
    function = lower(
        tmp_path,
        GUARDED_HALO_COPY.format(before=before, guard=guard),
        "integer::k",
    )
    with pytest.raises(ParallelizationError, match="IF at") as error:
        build_execution_plan(function)
    assert f"'{name}'" in error.value.message


def test_condition_behind_if_on_dummy_arguments_is_kept(tmp_path):
    function = lower(
        tmp_path,
        GUARDED_HALO_COPY.format(before="a(1)=2", guard="run>0"),
        "integer,intent(in)::run",
        "a,n,run",
    )
    (region,) = build_execution_plan(function).regions
    assert region.assumptions
