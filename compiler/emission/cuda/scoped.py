"""
Numerical entries borrowing common buffers through the versioned public ABI.
"""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent
from typing import Any, TypedDict

from compiler.analysis.effects import walk_loops
from compiler.emission.common.abi import list_abi_arguments, name_dimension
from compiler.emission.common.c_family import (
    TYPE_NAMES,
    indent,
    name_cpp_type,
    render_cpp_declaration,
    render_expression,
    render_wide_condition,
)
from compiler.emission.common.names import (
    name_device_pointer,
    name_handle,
    name_worker,
)
from compiler.emission.common.resources import RuntimeManifest
from compiler.emission.cuda.entry_analysis import (
    ENTRY_ABI_VERSION,
    EntryAnalysis,
    EntryCondition,
    EntryIdentity,
)
from compiler.emission.cuda.entry_body import EntryBody, GraphLaunchGroup
from compiler.emission.cuda.kernels import (
    generate_cpu_worker,
    generate_group_kernel,
    generate_kernel,
)
from compiler.emission.numerical_contract import (
    NumericalContract,
    make_numerical_build_contract,
    write_numerical_source_prologue,
)
from compiler.ir import ExecutionPlan, FunctionIR, collect_sized_arrays
from compiler.offload.config import OffloadConfig

__all__ = [
    "CUDA_SOURCE",
    "ENTRY_ABI_VERSION",
    "FORTRAN_SOURCE",
    "ScopedEmission",
    "ScopedReport",
    "ScopedSourcesReport",
    "generate_scoped",
]


class ArrayParameter(TypedDict):
    name: str
    rank: int
    dtype: str
    written: bool


class ScalarParameter(TypedDict):
    name: str
    dtype: str
    passing: str


class NumericalEnvironment(TypedDict):
    required: bool
    check: str


class RegionExecution(TypedDict):
    region: int
    gpu_available: bool
    protected_scalars: list[str]
    native_footprints: str
    reason: str | None

    # The loops whose iterations run at the same time, and those inside them
    # that run one iteration after another.
    parallel_loops: int
    sequential_loops: int


class GraphExecution(TypedDict):
    abi_version: int
    runtime_api: str
    groups: list[GraphLaunchGroup]


class ScopedReport(TypedDict):
    """
    The public description of a shared numerical entry: its ABI, dummy arguments
    and regions.
    """

    schema_version: int
    abi_version: int
    entry_abi_version: int
    numerical_contract: NumericalContract
    entry: str
    fortran_module: str
    fortran_procedure: str
    cuda_source: str
    fortran_source: str
    array_parameters: list[ArrayParameter]
    scalar_parameters: list[ScalarParameter]
    argument_order: list[str]
    modes: dict[str, int]
    conditions: list[str]
    numerical_environment: NumericalEnvironment
    runtime_provenance: dict[str, Any]
    host_threads: int
    definition_changes: list[str]
    sized: list[str]
    parallel_regions: int
    source: str
    region_execution: list[RegionExecution]
    graph_execution: GraphExecution


class ScopedSourcesReport(ScopedReport):
    """The entry's report with the manifest of the runtime it links."""

    runtime: RuntimeManifest


@dataclass(frozen=True)
class ScopedEmission:
    cuda: str
    fortran: str
    report: ScopedReport


# The modes an entry runs in, as its caller passes them.
_MODES = {"native": 0, "gpu": 1}

# The files an entry is published in.
CUDA_SOURCE = "shared_entry.cu"
FORTRAN_SOURCE = "shared_interface.f90"

# The versions of the entry's report and of the runtime ABI its code is written
# against.
_REPORT_SCHEMA_VERSION = 1
_RUNTIME_ABI_VERSION = 1


def _write_kernel_sources(
    function: FunctionIR, plan: ExecutionPlan, analysis: EntryAnalysis
) -> list[str]:
    """
    Write the kernel and the host worker of every region.

    After them comes the kernel of every group of regions.
    """
    abi = list_abi_arguments(function.parameters)
    lines: list[str] = []
    for region in plan.regions:
        protected = analysis.protected[region.id]

        # An ordinary nonvolatile reference allows the host optimizer to hoist
        # a guarded invariant load.
        # Protected inputs need observable reads at their original use sites,
        # including in outlined OpenMP workers.
        signature = ", ".join(
            render_cpp_declaration(a)
            if a.symbol.rank
            else f"const {'volatile ' if a.symbol in protected else ''}{name_cpp_type(a.symbol)} &{a.name}"
            for a in abi
        )
        signature += "".join(
            f", const {name_cpp_type(s)} &{s.cpp_name}"
            for s in analysis.captures[region.id]
        )
        lines.extend(generate_kernel(region))
        lines.extend(
            generate_cpu_worker(region, signature, name_worker(region))
        )
    for group in analysis.merged_launches:
        lines.extend(generate_group_kernel(group))
    return lines


def _write_prologue(
    function: FunctionIR, analysis: EntryAnalysis, identity: EntryIdentity
) -> list[str]:
    """
    Write the opening of the entry's C function.

    It checks the arguments, binds the scalars and the layouts of the arrays,
    and declares the locals.
    """
    arrays, scalars = analysis.arrays, analysis.scalars
    signature = [
        "fort_scope_t fort_context",
        "int fort_mode",
        *(f"fort_buffer_t {name_handle(s)}" for s in arrays),
        *(
            (
                f"const {name_cpp_type(s)} fort_value_{s.cpp_name}"
                if s.by_value
                else f"const {name_cpp_type(s)} *fort_scalar_{s.cpp_name}"
            )
            for s in scalars
        ),
    ]
    lines = [
        f'extern "C" int {identity.c_name}({", ".join(signature)}) {{',
        f'    fort_scoped::TracePosition fort_entry_trace(fort_context, "{identity.procedure_id}", "");',
        "    bool fort_entry_work_started=false;",
        "    const int fort_entry_result=[&]() -> int {",
        "    if (fort_scope_abi_version() != FORT_SCOPE_ABI_VERSION)",
        '        return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "incompatible shared runtime ABI");',
        f"    if (fort_mode < {_MODES['native']} || fort_mode > {_MODES['gpu']})",
        '        return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "unknown shared execution mode");',
    ]
    if function.requires_numerical_environment:
        lines += [
            "    if (!fort_runtime::numerical_environment_supported())",
            '        return fort_scope_report_error(FORT_SCOPE_BOUNDARY, "unsupported numerical environment for real short reduction");',
        ]
    for index, a in enumerate(arrays):
        for b in arrays[:index]:
            if a in analysis.written or b in analysis.written:
                lines += [
                    f"    if ({name_handle(a)} == {name_handle(b)})",
                    '        return fort_scope_report_error(FORT_SCOPE_ALIAS, "writable entry arguments alias");',
                ]
    for s in scalars:
        if s.by_value:
            lines += [
                f"    const {name_cpp_type(s)} &{s.cpp_name} = fort_value_{s.cpp_name};"
            ]
            continue
        lines += [
            f"    if (!fort_scalar_{s.cpp_name})",
            '        return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "null shared scalar argument");',
            f"    const {name_cpp_type(s)} &{s.cpp_name} = *fort_scalar_{s.cpp_name};",
        ]
    for a in arrays:
        field = a.cpp_name + "_layout"
        lines += [
            f"    fort_scope_layout {field}{{}};",
            f"    FORT_SHARED_CHECK(fort_scope_layout_get(fort_context, {name_handle(a)}, &{field}));",
            f"    if ({field}.rank != {a.rank} || {field}.type != {TYPE_NAMES[a.dtype].runtime} ||",
            f"        {field}.element_bytes != sizeof({name_cpp_type(a)}))",
            '        return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "entry layout/type mismatch");',
            f"    auto *{a.cpp_name} = static_cast<{name_cpp_type(a)} *>({field}.host);",
            f"    {name_cpp_type(a)} *{name_device_pointer(a)} = nullptr;",
        ]
        lines += [
            f"    const std::size_t {name_dimension(a, k + 1)} = {field}.extents[{k}];"
            for k in range(a.rank)
        ]

    # A region may be independent only for some values of the entry's scalars.
    # For others the entry does nothing and says so; its caller still has the
    # original statements.
    lines += [
        f"    if (!{_render_condition(condition)}) return FORT_SCOPE_DECLINED;"
        for condition in analysis.assumptions
    ]
    lines += [
        f"    {name_cpp_type(s)} {s.cpp_name};" for s in analysis.host_locals
    ]
    for s in arrays:
        if s.intent == "out":
            lines += [
                f"    FORT_SHARED_CHECK(fort_scope_forget_definition(fort_context, {name_handle(s)}));"
            ]
    return [
        *lines,
        f"    const bool fort_gpu_requested = fort_mode == {_MODES['gpu']};",
    ]


def _render_condition(condition: EntryCondition) -> str:
    """
    Render a condition as the entry tests it.

    The entry declines where the rendering is false.
    It reads a scalar only where the source does on its way to the region: for
    `n >= 3` behind `if (run > 0)`,
    `(!((fort_v1_run > 0)) || (static_cast<long long>(fort_v2_n) >= 3LL))`.
    The IF statements are rendered as the entry's body renders them.
    """
    tested = render_wide_condition(condition.condition)
    if not condition.enclosing:
        return tested

    enclosing = " && ".join(
        render_expression(item) for item in condition.enclosing
    )
    return f"(!({enclosing}) || {tested})"


# How the entry ends: an error after work has started cannot be answered by
# running the original statements.
_EPILOGUE = (
    "    return FORT_SCOPE_OK;",
    "    }();",
    "    if (fort_entry_result && fort_entry_work_started)",
    '        return fort_scope_execution_error(fort_context, "borrowed numerical entry failed after execution started; unsafe replay prohibited");',
    "    return fort_entry_result;",
    "}",
)


def _write_fortran_list(
    prefix: str, values: list[str], suffix: str, indentation: int
) -> list[str]:
    """
    Write a Fortran list of ``values`` between ``prefix`` and ``suffix``.

    Every value is on a continued line of its own, to stay within the line
    limits of free-form source. For the prefix ``call f(``, the values ``a``
    and ``b``, the suffix ``)`` and an indentation of 2:

      call f( &
          a, &
          b &
      )
    """
    if not values:
        return [" " * indentation + prefix + suffix]

    lines = [" " * indentation + prefix + " &"]
    lines.extend(
        " " * (indentation + 4)
        + value
        + (", &" if index < len(values) - 1 else " &" if suffix else "")
        for index, value in enumerate(values)
    )
    if suffix:
        lines.append(" " * indentation + suffix)
    return lines


def _write_fortran_interface(
    analysis: EntryAnalysis, identity: EntryIdentity
) -> str:
    """
    Write the module through which Fortran calls the entry.

    For an entry that takes an array ``u`` and an INTEGER scalar ``n``:

    module fort_shared_e6a9bfa9d18f
      use iso_c_binding
      implicit none
      private
      public :: run
      interface
        function run( &
            fort_context, &
            fort_mode, &
            fort_v0_u_handle, &
            fort_v1_n &
        ) bind(C, name='cpp_fort_shared_e6a9bfa9d18f') result(fort_status)
          import :: c_int, c_int64_t, c_double, c_float, c_bool
          integer(c_int) :: fort_status
          integer(c_int64_t), value :: fort_context
          integer(c_int), value :: fort_mode
          integer(c_int64_t), value :: fort_v0_u_handle
          integer(c_int), intent(in) :: fort_v1_n
        end function
      end interface
    end module fort_shared_e6a9bfa9d18f
    """
    arrays, scalars = analysis.arrays, analysis.scalars
    dummy_arguments = [
        "fort_context",
        "fort_mode",
        *[name_handle(s) for s in arrays],
        *[s.cpp_name for s in scalars],
    ]
    header = "\n".join(
        _write_fortran_list(
            "function run(",
            dummy_arguments,
            f") bind(C, name='{identity.c_name}') result(fort_status)",
            4,
        )
    )

    # The declarations of the arrays' handles and of the scalars.
    # Each ends its own line, so that an entry without any leaves no empty line.
    declarations = "".join(
        [
            *(
                f"      integer(c_int64_t), value :: {name_handle(s)}\n"
                for s in arrays
            ),
            *(
                f"      {TYPE_NAMES[s.dtype].fortran}, intent(in)"
                + (", value" if s.by_value else "")
                + f" :: {s.cpp_name}\n"
                for s in scalars
            ),
        ]
    )
    return dedent("""\
        module {name}
          use iso_c_binding
          implicit none
          private
          public :: run
          interface
        {header}
              import :: c_int, c_int64_t, c_double, c_float, c_bool
              integer(c_int) :: fort_status
              integer(c_int64_t), value :: fort_context
              integer(c_int), value :: fort_mode
        {declarations}    end function
          end interface
        end module {name}
        """).format(
        name=identity.name, header=header, declarations=declarations
    )


def _build_report(
    function: FunctionIR,
    plan: ExecutionPlan,
    config: OffloadConfig,
    analysis: EntryAnalysis,
    identity: EntryIdentity,
    launches: list[GraphLaunchGroup],
) -> ScopedReport:
    arrays, scalars, protected = (
        analysis.arrays,
        analysis.scalars,
        analysis.protected,
    )
    return {
        "schema_version": _REPORT_SCHEMA_VERSION,
        "abi_version": _RUNTIME_ABI_VERSION,
        "entry_abi_version": ENTRY_ABI_VERSION,
        "numerical_contract": make_numerical_build_contract(),
        "entry": identity.c_name,
        "fortran_module": identity.name,
        "fortran_procedure": "run",
        "cuda_source": CUDA_SOURCE,
        "fortran_source": FORTRAN_SOURCE,
        "array_parameters": [
            {
                "name": s.name,
                "rank": s.rank,
                "dtype": s.dtype.value,
                "written": s in analysis.written,
            }
            for s in arrays
        ],
        "scalar_parameters": [
            {
                "name": s.name,
                "dtype": s.dtype.value,
                "passing": "value" if s.by_value else "reference",
            }
            for s in scalars
        ],
        "argument_order": [
            "context",
            "mode",
            *[s.name for s in arrays],
            *[s.name for s in scalars],
        ],
        "modes": dict(_MODES),
        # With conditions, the entry returns FORT_SCOPE_DECLINED where one does
        # not hold.
        "conditions": [
            _render_condition(condition) for condition in analysis.assumptions
        ],
        "numerical_environment": {
            "required": function.requires_numerical_environment,
            "check": "fort_runtime::numerical_environment_supported",
        },
        "runtime_provenance": identity.provenance.make_report(),
        "host_threads": config.host_threads,
        "definition_changes": [s.name for s in arrays if s.intent == "out"],
        # The arrays of whose extents the entry makes a value.
        # Any other array it only reaches into, so that a caller may hand it
        # something else where a right program reads none of its elements.
        "sized": sorted(
            s.name.lower()
            for s in collect_sized_arrays(function.body)
            if s in arrays
        ),
        "parallel_regions": len(plan.regions),
        "source": function.source,
        "region_execution": [
            {
                "region": r.id,
                "gpu_available": not protected[r.id],
                "protected_scalars": [
                    s.name for s in sorted(protected[r.id], key=lambda s: s.id)
                ],
                "native_footprints": (
                    "whole-resource"
                    if analysis.protected_footprints[r.id]
                    else "physical-sections"
                ),
                "reason": (
                    "CUDA value capture would evaluate a protected scalar"
                    if protected[r.id]
                    else None
                ),
                "parallel_loops": len(r.loops),
                "sequential_loops": sum(1 for _ in walk_loops(r.body)),
            }
            for r in plan.regions
        ],
        "graph_execution": {
            "abi_version": _RUNTIME_ABI_VERSION,
            "runtime_api": "fort_scope_graph_enqueue_v1",
            "groups": launches,
        },
    }


def generate_scoped(
    function: FunctionIR,
    plan: ExecutionPlan,
    config: OffloadConfig,
    common_header: str,
) -> ScopedEmission:
    """
    Generate the CUDA source, the Fortran interface and the report of an entry.

    ``common_header`` is the file name that the CUDA source includes.
    """
    analysis = EntryAnalysis.analyze(function, plan)
    identity = EntryIdentity.make(function, plan)
    body = EntryBody(function, config, identity, analysis)
    lines = [
        "#include <type_traits>",
        "#include <cuda_runtime.h>",
        "#ifdef _OPENMP",
        "#include <omp.h>",
        "#endif",
        "#define FORT_OFFLOAD_ENABLED 1",
        f'#include "{common_header}"',
        '#include "scoped_entry.hpp"',
        "#define FORT_SHARED_CHECK(expr) do { int fort_check_result = (expr); if (fort_check_result) return fort_check_result; } while (false)",
        f"namespace generated_kernels::{identity.name} {{",
        "using namespace indexing;",
        *_write_kernel_sources(function, plan, analysis),
        *_write_prologue(function, analysis, identity),
        *indent(body.write_execution(plan)),
        *_EPILOGUE,
        "}",
        "#undef FORT_SHARED_CHECK",
        "",
    ]
    fortran = _write_fortran_interface(analysis, identity)
    report = _build_report(
        function, plan, config, analysis, identity, list(body.launches.values())
    )
    return ScopedEmission(
        write_numerical_source_prologue() + "\n".join(lines),
        fortran,
        report,
    )
