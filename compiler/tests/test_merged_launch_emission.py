"""
Adjacent regions that are not known to depend on each other share one queued
launch.
"""

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent

import pytest

from compiler.driver.options import CompilerOptions
from compiler.driver.pipeline import prepare_function
from compiler.emission.cuda.scoped import generate_scoped
from compiler.frontend import lower_file
from compiler.offload.config import OffloadConfig


def emit(
    body,
    *,
    declarations="real(8),intent(inout)::u(:),v(:),w(:)\nreal(8),intent(in)::x(:)",
):
    source = dedent("""\
        module faces
        contains
        subroutine update(u,v,w,x,n)
        {declarations}
        integer,intent(in)::n
        integer::i
        {body}
        end subroutine
        end module
        """).format(declarations=declarations, body=body)
    with TemporaryDirectory() as directory:
        path = Path(directory, "faces.f90")
        path.write_text(source)
        function, plan = prepare_function(
            lower_file(path, "update"), options=CompilerOptions()
        )
    return plan, generate_scoped(
        function, plan, OffloadConfig(), "common_functions.cuh"
    )


def list_merged_groups(emitted):
    return [
        group["regions"]
        for group in emitted.report["graph_execution"]["groups"]
        if len(group["regions"]) > 1
    ]


def test_independent_regions_of_different_extent_share_one_launch():
    # Different trip counts keep loop fusion away; the arrays are distinct.
    plan, emitted = emit(
        dedent("""\
            do i=1,n
            u(i)=2*u(i)
            enddo
            do i=1,n-1
            v(i)=x(i)+v(i)
            enddo
            do i=1,n-2
            w(i)=x(i)
            enddo""")
    )
    assert len(plan.regions) == 3
    assert list_merged_groups(emitted) == [[0, 1, 2]]
    cuda = emitted.cuda
    assert cuda.count("static __global__ void kernel_group_0_1_2_device(") == 1

    # Each member keeps its own kernel for the one-region-per-launch path.
    for region in range(3):
        assert f"static __global__ void kernel_region_{region}_device(" in cuda
        assert f"kernel_region_{region}_points(" in cuda
    assert cuda.count("fort_scope_graph_enqueue_members_v1(") == 1

    # The group launch passes every member's arguments, in member order.
    kernel = cuda.split("static __global__ void kernel_group_0_1_2_device(", 1)[
        1
    ].split(") {", 1)
    parameters = [
        line.strip().rstrip(",") for line in kernel[0].strip().splitlines()
    ]
    assert [
        name.rsplit(" ", 1)[1].split("_")[1] for name in parameters
    ] == sorted(name.rsplit(" ", 1)[1].split("_")[1] for name in parameters)
    count_line = re.search(r"fort_graph_kernel\.argument_count = (\d+);", cuda)
    assert count_line is not None
    assert int(count_line.group(1)) == len(parameters)

    # Every thread walks each member from the same starting point.
    calls = re.findall(
        r"kernel_region_(\d)_points\(.*fort_internal_grid_stride, fort_internal_point\);",
        kernel[1],
    )
    assert calls == ["0", "1", "2"]


@pytest.mark.parametrize(
    "body",
    [
        # The second region reads what the first writes.
        dedent("""\
            do i=1,n
            u(i)=x(i)
            enddo
            do i=1,n-1
            v(i)=u(i)
            enddo"""),
        # Both write the same array, and the second section lies inside the
        # first whenever both loops run.
        dedent("""\
            do i=1,n
            u(i)=x(i)
            enddo
            do i=2,n-1
            u(i)=0
            enddo"""),
        # The second region writes what the first reads.
        dedent("""\
            do i=1,n
            u(i)=v(i)
            enddo
            do i=1,n-1
            v(i)=x(i)
            enddo"""),
        # A condition does not help sections whose bounds do meet.
        dedent("""\
            do i=1,n
            if (n>=3) then
            u(i)=x(i)
            endif
            enddo
            do i=2,n-1
            if (n>=3) then
            u(i)=0
            endif
            enddo"""),
    ],
)
def test_regions_that_may_depend_on_each_other_keep_their_own_launches(body):
    plan, emitted = emit(body)
    assert len(plan.regions) == 2
    assert list_merged_groups(emitted) == []
    assert "kernel_group_" not in emitted.cuda
    assert "fort_scope_graph_enqueue_members_v1" not in emitted.cuda
    assert emitted.cuda.count("fort_scope_graph_enqueue_v1(") == 2


@pytest.mark.parametrize(
    "body",
    [
        # The sections never meet: the ghost layers of two opposite faces are
        # like this.
        dedent("""\
            do i=1,n-2
            u(i)=x(i)
            enddo
            do i=n-1,n
            u(i)=0
            enddo"""),
        # Whether they meet depends on n; the runtime decides on the actual
        # sections.
        dedent("""\
            do i=1,3
            u(i)=x(i)
            enddo
            do i=n-1,n
            u(i)=0
            enddo"""),
        # Under a condition the sections are upper bounds, and bounds that never
        # meet are enough: this is what a selection's guard makes of the ghost
        # layers of two opposite faces.
        dedent("""\
            do i=1,n-2
            if (n>=3) then
            u(i)=x(i)
            endif
            enddo
            do i=n-1,n
            if (n>=3) then
            u(i)=0
            endif
            enddo"""),
    ],
)
def test_regions_that_write_sections_of_one_array_not_known_to_meet_share_a_launch(
    body,
):
    plan, emitted = emit(body)
    assert len(plan.regions) == 2
    assert list_merged_groups(emitted) == [[0, 1]]
    assert "kernel_group_0_1_device" in emitted.cuda

    # The members' own tasks stay behind the group launch for the case that the
    # runtime refuses it.
    assert emitted.cuda.count("fort_scope_graph_enqueue_v1(") == 2


@pytest.mark.parametrize(
    "body",
    [
        # The bound of the region's own loop.
        dedent("""\
            do i=1,x(1)
            u(i)=2*u(i)
            enddo"""),
        # The bound of a sequential loop around the region's own, which the
        # entry evaluates first, where the source does.
        dedent("""\
            do j=1,x(1)
            do i=1,n
            u(i)=u(i)+j
            enddo
            enddo"""),
    ],
)
def test_a_region_whose_bounds_read_an_array_runs_where_it_stands(body):
    plan, emitted = emit(
        body,
        declarations=dedent("""\
            real(8),intent(inout)::u(:),v(:),w(:)
            integer,intent(in)::x(:)
            integer::j"""),
    )
    assert len(plan.regions) == 1
    assert emitted.report["graph_execution"]["groups"] == []
    assert "fort_scope_graph_enqueue_v1(" not in emitted.cuda


def test_a_dependent_region_splits_the_run_and_later_regions_regroup():
    body = dedent("""\
        do i=1,n
        u(i)=x(i)
        enddo
        do i=1,n-1
        v(i)=u(i)
        enddo
        do i=1,n-2
        w(i)=x(i)
        enddo""")
    plan, emitted = emit(body)
    assert len(plan.regions) == 3

    # The first cannot join the second, which reads its result; the second and
    # third can share.
    assert list_merged_groups(emitted) == [[1, 2]]
    assert "kernel_group_1_2_device" in emitted.cuda
    assert emitted.cuda.count("fort_scope_graph_enqueue_members_v1(") == 1


def test_members_keep_their_own_code_as_the_fallback():
    _plan, emitted = emit(
        dedent("""\
            do i=1,n
            u(i)=2*u(i)
            enddo
            do i=1,n-1
            v(i)=x(i)
            enddo""")
    )
    cuda = emitted.cuda
    attempt = cuda.index("fort_scope_graph_enqueue_members_v1(")
    fallback = cuda.index("if (!fort_graph_done) {", attempt)

    # One queued task per member remains behind the refused or unavailable group
    # launch.
    assert cuda.count("fort_scope_graph_enqueue_v1(", fallback) == 2

    # Only forced device placement attempts the group; automatic placement
    # decides per region.
    assert "if (fort_gpu_requested) {" in cuda[:attempt]
    assert "if (fort_graph_queued) {" in cuda[attempt:fallback]
