"""Public source-extraction packages for independently normalized procedures.

Extraction owns normalization/capture/OpenMP facts. The compiler checks their
source identity, bindings and coordinate contract, then proves numerical legality
using its ordinary frontend. Original procedure definition events stay in clones.
"""

from __future__ import annotations

from dataclasses import dataclass

from fparser.two import Fortran2003 as F

from compiler.frontend.lowering import SCALARIZED_ELEMENTS
from compiler.frontend.source_effects import Binding, Routine, Scope, SourceEffects
from compiler.frontend.syntax import kind_of
from compiler.ir import CompilationError
from compiler.ir.integers import fits_integer, integer_text

# The types an entry takes as arrays and scalar values: REAL of either kind and default INTEGER.
NUMERIC_TYPES = frozenset({("real", 4), ("real", 8), ("integer", 4)})
# The LOGICAL kinds that the variables of an entry's own may have.
LOGICAL_TYPES = frozenset({("logical", 1), ("logical", 4)})
# Default INTEGER and default LOGICAL, each as a type and its kind.
DEFAULT_INTEGER = ("integer", 4)
DEFAULT_LOGICAL = ("logical", 4)

# Attributes of a variable that decide whether a region may take it for its own, or be given it: storage that
# something else may reach or that an allocation decides; that, or storage a procedure keeps from call to call;
# and an association that may not be there, or may change, while the region runs.
REACHABLE = frozenset({"allocatable", "pointer", "target"})
LASTING = REACHABLE | {"save"}
UNCERTAIN = frozenset({"optional", "volatile", "asynchronous"})

# The inquiries about an array that an entry answers from the bounds and extents it is given.
ARRAY_INQUIRIES = frozenset({"lbound", "ubound", "size"})
# The INTEGER kind in which the conditions of an entry's call compare bounds and extents.
GUARD_KIND = "c_int64_t"

_CONSTANT_BOUNDS = "inline private arrays require constant explicit bounds"


@dataclass(frozen=True)
class Parameter:
    name: str
    resource: str
    rank: int
    lower_bound_dimension: int | None = None


def resource_binding(analysis: SourceEffects, routine: Routine, resource: str) -> Binding:
    """Resolve a source resource through actual visible bindings, including aliases."""
    if "%" in resource:
        base, fields = resource.split("%", 1)
        owner = resource_binding(analysis, routine, base)
        binding = analysis._binding(routine.scope, F.Data_Ref(owner.name + "%" + fields))
        if binding is None or binding.root != resource:
            raise CompilationError("numerical component resource differs from its original source binding")
        return binding
    if resource.startswith("argument::"):
        name = resource.split("::", 1)[1]
        binding = routine.scope.bindings.get(name)
        if name not in routine.arguments or binding is None:
            raise CompilationError("numerical source resource is not an original argument: " + resource)
        return binding
    candidates = {resource.rsplit("::", 1)[-1]}
    visited: set[str] = set()

    def imported(module: str) -> None:
        target = analysis.modules.get(module)
        if target is None or module in visited:
            return
        visited.add(module)
        candidates.update(target.bindings)
        candidates.update(target.imports)
        for name in target.wildcards:
            imported(name)

    current: Scope | None = routine.scope
    while current:
        candidates.update(current.bindings)
        candidates.update(current.imports)
        for module in current.wildcards:
            imported(module)
        current = current.parent
    for name in sorted(candidates):
        binding = analysis._binding(routine.scope, name)
        if binding and binding.root == resource:
            return binding
    raise CompilationError("numerical source resource is unavailable in original procedure: " + resource)


def fixed_bounds(routine: Routine, binding: Binding) -> tuple[tuple[int, int], ...]:
    """The constant bounds of a local array, ``(lower, upper)`` per axis, within the element budget."""
    if not binding.rank or len(binding.shape_nodes) != binding.rank:
        raise CompilationError(_CONSTANT_BOUNDS)
    result: list[tuple[int, int]] = []
    elements = 1
    scope = binding.declaring_scope or routine.scope
    for axis in binding.shape_nodes:
        if kind_of(axis) != "Explicit_Shape_Spec" or axis.items[1] is None:
            raise CompilationError(_CONSTANT_BOUNDS)
        try:
            lower = scope.constant(axis.items[0]) if axis.items[0] is not None else 1
            upper = scope.constant(axis.items[1])
        except CompilationError as error:
            raise CompilationError(_CONSTANT_BOUNDS) from error
        if not fits_integer(lower) or not fits_integer(upper):
            raise CompilationError("inline private array bounds exceed the INTEGER ABI")
        elements *= max(0, upper - lower + 1)
        result.append((lower, upper))
    if elements > SCALARIZED_ELEMENTS:
        raise CompilationError("inline private array exceeds the bounded element budget")
    return tuple(result)


def fixed_shape(routine: Routine, binding: Binding) -> tuple[str, ...]:
    """The shape of a local array with constant bounds, as its declaration writes it."""
    return tuple(f"{integer_text(lower)}:{integer_text(upper)}" for lower, upper in fixed_bounds(routine, binding))
