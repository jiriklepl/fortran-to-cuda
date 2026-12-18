"""
Bounded source effects for native calls, independent of numerical lowering.

This analysis never executes bounds or rewrites original calls. Its sections are
conservative whole resources; logical array subscripts are retained as evidence,
not mistaken for physical transfer coordinates. Unknown effects are boundaries.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from fparser.two.utils import Base, walk

from compiler.frontend.component_bindings import (
    register_associates,
    register_types,
    resolve_binding,
)
from compiler.frontend.kind_imports import KindImports
from compiler.frontend.kinds import KindScope
from compiler.frontend.resolver import (
    Resolver,
    list_brought_from,
    read_access,
)
from compiler.frontend.source_inputs import SourceInputs
from compiler.frontend.source_scopes import (
    Binding,
    BindingRecord,
    KindSelector,
    Lookup,
    PartRecord,
    Routine,
    Scope,
    evaluate_kinds,
    is_exported,
    list_use_sources,
    make_schema_lookup,
)
from compiler.frontend.syntax import (
    find_kind_selector,
    find_part,
    get_result_name,
    get_routine_name,
    kind_of,
    list_children,
    list_dummy_argument_names,
    read_header_prefix,
    read_intrinsic_type_spec,
    read_module_name,
    require_part,
)
from compiler.frontend.uses import (
    IEEE_MODULES,
    IEEE_NAMES,
    UseStatement,
    read_use_statement,
)
from compiler.ir import CompilationError, FileLine, SourceLocation

if TYPE_CHECKING:
    from compiler.scopes.resident_entries import _BoundProcedures

__all__ = [
    "Binding",
    "BindingRecord",
    "PartRecord",
    "Routine",
    "Scope",
    "SourceEffects",
]


def _attach_execution_directives(node: Base) -> None:
    """
    Recover original executable prefixes that fparser stores in specs.

    For

        subroutine s(a, n)
            real :: a(n)
            !$omp parallel
            !$omp do
            do i = 1, n

    fparser ends the specification part with the two comments. They become
    the first nodes of the execution part.

    Move the existing comment nodes, never manufactured spans or directives.
    Only a trailing comment suffix beginning a parallel region qualifies;
    declaration directives and comments separated by declarations stay put.
    All source identities are captured after this parser normalization.
    """
    specification, execution = (
        find_part(node, "Specification_Part"),
        find_part(node, "Execution_Part"),
    )

    def detach_prefixes(parent: Base) -> None:
        if not hasattr(parent, "content"):
            return

        children: list[Base] = []
        for child in parent.content:
            if kind_of(child) in {
                "Block_Nonlabel_Do_Construct",
                "Block_Label_Do_Construct",
                "If_Construct",
                "Associate_Construct",
            }:
                while child.content and kind_of(child.content[0]) == "Comment":
                    children.append(child.content.pop(0))
            detach_prefixes(child)
            children.append(child)
        parent.content[:] = children

    # A previous team's join must not become part of a following loop merely
    # because fparser attached its leading comments there.
    # Preserve the actual comment objects and their order before recording
    # original-source roles.
    if execution is not None:
        detach_prefixes(execution)

    if specification is None or execution is None:
        return

    containers: list[tuple[Base, Base]]
    trailing: list[Base]
    containers, trailing = [], []
    for child in reversed(specification.content):
        if kind_of(child) == "Comment":
            containers.append((specification, child))
            trailing.insert(0, child)
        elif kind_of(child) == "Implicit_Part":
            for item in reversed(child.content):
                if kind_of(item) != "Comment":
                    break
                containers.append((child, item))
                trailing.insert(0, item)
            if any(kind_of(item) != "Comment" for item in child.content):
                break
        else:
            break

    directives = [
        str(item).strip().lower()
        for item in trailing
        if str(item).lstrip().lower().startswith("!$omp")
    ]
    if (
        not directives
        or re.match(r"!\$omp\s+parallel(?:\s|$)", directives[0]) is None
    ):
        return

    for parent, comment in containers:
        del parent.content[
            next(
                index
                for index, item in enumerate(parent.content)
                if item is comment
            )
        ]
    specification.content[:] = [
        child
        for child in specification.content
        if kind_of(child) != "Implicit_Part" or child.content
    ]
    execution.content[:0] = trailing


# What stands for the module in the identity of a procedure that no module of
# the sources has.
# In this order: a procedure of an intrinsic module, one without a module, a
# main program, and one that is declared without a body to call.
_INTRINSIC = "$intrinsic"
_EXTERNAL = "$external"
_PROGRAM = "$program"
_UNRESOLVED = "$unresolved_procedure"

# What stands for the module in the resource of a dummy argument.
_ARGUMENT = "argument"

# The subprograms a module or a procedure contains.
_SUBPROGRAMS = frozenset({"Subroutine_Subprogram", "Function_Subprogram"})

# The intrinsic modules whose USE brings procedures and no variables.
_IEEE_USED = IEEE_MODULES | {"ieee_features"}

# The IEEE module that both others export the exception procedures of.
_IEEE_EXCEPTIONS_MODULE = "ieee_exceptions"

# The IEEE procedures that two intrinsic modules export as one: a USE of each
# under one local name is no ambiguity.
_IEEE_EXCEPTIONS = {
    "ieee_get_halting_mode",
    "ieee_set_halting_mode",
    "ieee_all",
    "ieee_usual",
    "ieee_invalid",
    "ieee_overflow",
    "ieee_divide_by_zero",
    "ieee_underflow",
    "ieee_inexact",
}

# The intrinsic procedures that read the IEEE exception flags.
_IEEE_OBSERVERS = frozenset({"ieee_get_flag", "ieee_get_status"})

# The parts of an interface block that declares procedures without implementing
# or naming any.
_INTERFACE_BODIES = frozenset(
    {
        "Interface_Stmt",
        "End_Interface_Stmt",
        "Subroutine_Body",
        "Function_Body",
        "Comment",
    }
)

# How deep lookups through USE and host association, and helper calls, may nest.
_DEPTH = 8

# How many type inspections one call's actual arguments may take, unless a
# consumer says.
_OPERATIONS = 4096


class _Visited(NamedTuple):
    """A name that a lookup of procedures has already looked up in a scope."""

    module: str

    # The ``id`` of the scope, which tells apart the scopes of one module.
    scope_id: int

    name: str


def _find_ieee_procedure(identity: str) -> str | None:
    """
    Find the name of the procedure of an IEEE module that an identity is of.

    For ``$intrinsic::ieee_arithmetic::ieee_is_nan`` it is ``ieee_is_nan``.
    Returns None for any other identity.
    """
    pieces = identity.split("::")
    if (
        len(pieces) == 3
        and pieces[0] == _INTRINSIC
        and pieces[1] in IEEE_MODULES
    ):
        return pieces[2]
    return None


def _find_ieee_export(identity: str) -> str | None:
    """
    Find the one identity of an IEEE exception procedure exported by both
    modules.

    For ``$intrinsic::ieee_arithmetic::ieee_overflow`` it is
    ``$intrinsic::ieee_exceptions::ieee_overflow``. Returns None for any
    other identity.
    """
    name = _find_ieee_procedure(identity)
    return (
        "::".join((_INTRINSIC, _IEEE_EXCEPTIONS_MODULE, name))
        if name in _IEEE_EXCEPTIONS
        else None
    )


def _names_no_variable(scope: Scope, name: str) -> bool:
    """
    Tell whether a scope gives a name a meaning that is no variable.

    Such a meaning is an alias that is not followed, or a procedure of an
    intrinsic module.
    """
    return (
        name in scope.hidden
        or name in scope.intrinsic_procedures
        or name in IEEE_NAMES
        and bool(scope.intrinsic_wildcards)
    )


def _read_declared_type(spec: Base, scope: Scope) -> tuple[str, int | None]:
    """
    Read the type and kind an ``Intrinsic_Type_Spec`` declares in a scope.

    For ``real(8)`` they are ``("real", 8)``. The kind is None where it cannot
    be evaluated yet.
    """
    try:
        return read_intrinsic_type_spec(
            spec, scope.kinds, SourceLocation(FileLine(str(scope.path)), ())
        )
    except CompilationError:
        return str(spec.items[0]).lower(), None


def _list_interface_names(node: Base) -> list[str]:
    """
    List the names of the procedures whose interfaces an interface block gives.
    """
    headers = (
        find_part(item, "Subroutine_Stmt")
        if kind_of(item) == "Subroutine_Body"
        else find_part(item, "Function_Stmt")
        if kind_of(item) == "Function_Body"
        else None
        for item in list_children(node)
    )
    return [
        get_routine_name(header) for header in headers if header is not None
    ]


def _register_interface(scope: Scope, node: Base) -> bool:
    """
    Register what an interface block declares in a scope.

    Returns False for a block whose effect is not known.
    """
    start = require_part(node, "Interface_Stmt")
    abstract = start.items[0] == "ABSTRACT"
    generic = (
        str(start.items[0]).lower()
        if start.items[0] is not None and not abstract
        else None
    )
    members: list[tuple[str, str]] = []
    for item in list_children(node):
        if kind_of(item) == "Procedure_Stmt":
            members += [
                (scope.module, str(p).lower()) for p in item.items[0].items
            ]

    bodies_only = all(
        kind_of(item) in _INTERFACE_BODIES for item in list_children(node)
    )
    if abstract and bodies_only:
        # An abstract interface executes nothing and supplies no callable
        # implementation.
        # Keep its identifiers in the existing unresolved-procedure namespace:
        # they shadow intrinsics/source targets, including through USE renames,
        # without granting direct or dummy-procedure dispatch.
        scope.procedure_arguments.update(_list_interface_names(node))
    elif generic and members:
        # Separate original interface blocks contribute to one generic; later
        # blocks must not hide earlier specifics.
        scope.generics.setdefault(generic, []).extend(members)
    elif generic is None and bodies_only:
        # An explicit external declaration executes nothing.
        # Keep its names as external/shadowing bindings; each call still needs
        # independent source/effect/interface authority.
        # An unrelated opaque declaration must not poison the effects of
        # numerical work elsewhere in this original routine.
        scope.externals.update(_list_interface_names(node))
    else:
        return False
    return True


def _register_procedure_declaration(
    scope: Scope, node: Base, arguments: Sequence[str]
) -> bool:
    """
    Register the names of a procedure declaration statement in a scope.

    ``arguments`` are the names of the dummy arguments of the scope's
    procedure. Returns False where the statement does more than name
    procedures.
    """
    interface, attributes, entities = node.items
    if (
        kind_of(interface) != "Name"
        or attributes is not None
        or not all(kind_of(item) == "Name" for item in list_children(entities))
    ):
        return False

    # Merely declaring an ordinary dummy procedure executes nothing.
    # An invocation still needs its own resolved source target; never infer its
    # effects from this type.
    names = {str(item).lower() for item in list_children(entities)}
    scope.procedure_arguments.update(names.intersection(arguments))
    scope.externals.update(names)
    return True


class SourceEffects:
    # Set by a consumer: whether a field of the elements of a rank-one array of
    # derived type is one array resource (``find_component_access``).
    element_fields = False

    # Set by a consumer: whether a fixed scalar field of an element of a native
    # array is native metadata (``find_component_access``).
    _native_metadata = False

    # Kept by ``scopes.resident_entries`` once worked out: the last names of all
    # procedures.
    # ``hasattr`` tells whether it has been.
    procedure_names: set[str]

    # Kept by ``scopes.resident_entries`` once worked out: what derived types
    # bind.
    # ``hasattr`` tells whether it has been.
    bound_procedures: _BoundProcedures

    def __init__(
        self,
        paths: Iterable[Path],
        *,
        operations: int = _OPERATIONS,
        program_roots: tuple[str, ...] = (),
    ):
        """
        Analyse the sources at ``paths``.

        ``operations`` bounds the type inspection of one call's actual
        arguments; ``program_roots`` names the main programs
        (``$program::name``) whose bodies are analysed as procedures.
        """
        if operations < 1:
            raise CompilationError("source effect budgets must be positive")

        self.depth_limit, self.procedure_limit, self.operation_limit = (
            _DEPTH,
            1,
            operations,
        )
        self.modules: dict[str, Scope]
        self.routines: dict[str, Routine]
        self.modules, self.routines = {}, {}
        self.functions: set[str] = set()
        self.numerical_helpers: dict[str, Routine] = {}

        # Which scope gives a name its meaning, in the modules of the sources.
        self.resolver = Resolver(
            lambda module: (
                self.modules[module].node if module in self.modules else None
            )
        )

        # What the names of variables and of derived types mean in the scopes.
        self.variables: Lookup[Binding] = Lookup(
            self.resolver,
            self.modules,
            lambda scope, name: scope.bindings.get(name),
            closed=_names_no_variable,
        )
        self.derived_types = make_schema_lookup(self.resolver, self.modules)

        # The scope of each statement of a BLOCK or ASSOCIATE construct, by the
        # identity of its node.
        self._source_scopes: dict[int, Scope] = {}

        # The procedure each resolved CALL statement calls, by the identity of
        # its node.
        self.resolved_calls: dict[int, Routine] = {}

        inputs = SourceInputs(paths)
        self.sources = inputs.sources

        # The declarations whose kinds are evaluated once the imports of their
        # scopes are known.
        self.kind_expressions: list[KindSelector] = []

        if any(
            not name.startswith(_PROGRAM + "::")
            or not re.fullmatch(
                r"[a-z][a-z0-9_]*", name.removeprefix(_PROGRAM + "::")
            )
            for name in program_roots
        ):
            raise CompilationError(
                "program metadata requires exact named original program roots"
            )

        external_nodes, program_nodes = self._read(inputs, program_roots)
        for scope in self.modules.values():
            scope.issues = self._read_specification(scope)
            if scope.module == _ARGUMENT:
                scope.issues.append(
                    "source module name argument collides with canonical dummy resources"
                )

        for scope in self.modules.values():
            for node in list_children(
                find_part(scope.node, "Module_Subprogram_Part")
            ):
                if kind_of(node) in _SUBPROGRAMS:
                    self._register_procedure(scope, node)

        for filename, node in external_nodes:
            self._register_procedure(
                Scope(_EXTERNAL, filename, node), node, source_kind="external"
            )

        for filename, node in program_nodes:
            self._register_program(filename, node)

        self._resolve_kinds()
        for routine in self.numerical_helpers.values():
            register_associates(self, routine)

        self.variables.remember()
        self.derived_types.remember()

    def _read(
        self, inputs: SourceInputs, program_roots: tuple[str, ...]
    ) -> tuple[list[tuple[Path, Base]], list[tuple[Path, Base]]]:
        """
        Parse the sources and register their modules.

        Returns the subroutines of no module and the main programs asked for,
        each with its file. The functions of no module are known by name only.
        """
        external_nodes: list[tuple[Path, Base]] = []
        program_nodes: list[tuple[Path, Base]] = []
        source_nodes = 0
        for filename in inputs.paths:
            tree = inputs.parse(filename)
            for node in list_children(tree):
                if (
                    kind_of(node) == "Main_Program"
                    and (statement := find_part(node, "Program_Stmt"))
                    is not None
                    and f"{_PROGRAM}::{str(statement.items[1]).lower()}"
                    in program_roots
                ):
                    program_nodes.append((filename, node))
                elif kind_of(node) == "Subroutine_Subprogram":
                    external_nodes.append((filename, node))
                elif kind_of(node) == "Function_Subprogram":
                    name = (
                        f"{_EXTERNAL}::"
                        f"{get_routine_name(require_part(node, 'Function_Stmt'))}"
                    )
                    if name in self.functions:
                        raise CompilationError(
                            "duplicate external source procedure " + name
                        )

                    self.functions.add(name)

            for node in walk(tree):
                source_nodes += isinstance(node, Base)
                if kind_of(node) != "Module":
                    continue

                module = read_module_name(node)
                if module in self.modules:
                    raise CompilationError(f"duplicate source module {module}")

                self.modules[module] = Scope(module, filename, node)

        # One bound for the procedures and declarations a lookup may pass: the
        # size of the sources.
        self.procedure_limit = max(1, source_nodes)
        return external_nodes, program_nodes

    def _resolve_kinds(self) -> None:
        """
        Give every declaration the kind that its selector has once the scopes
        have the constants they import.
        """
        imports = KindImports(self)
        for scope in self.modules.values():
            imports.import_into(scope)
        for routine in self.routines.values():
            imports.import_into(routine.scope)
        for qualified, routine in self.numerical_helpers.items():
            if qualified not in self.routines:
                imports.import_into(routine.scope)
        evaluate_kinds(self.kind_expressions)

    def _register_procedure(
        self, parent: Scope, node: Base, *, source_kind: str = "module"
    ) -> None:
        """
        Register a subroutine or a function of a module, of a procedure or of
        no module, and what it contains.

        ``source_kind`` says which of these a subroutine is; a function says it
        for itself.
        """
        _attach_execution_directives(node)
        function = kind_of(node) == "Function_Subprogram"
        stmt = require_part(
            node, "Function_Stmt" if function else "Subroutine_Stmt"
        )
        name = get_routine_name(stmt)
        qualified = getattr(parent, "qualified", parent.module) + "::" + name
        if qualified in self.routines or qualified in self.functions:
            raise CompilationError("duplicate source procedure " + qualified)

        child = Scope(
            parent.module,
            parent.path,
            node,
            parent if source_kind != "external" else None,
        )
        child.qualified = qualified
        parent.procedures[name] = qualified
        arguments = tuple(list_dummy_argument_names(stmt))
        issues = parent.issues + self._read_specification(
            child, arguments, qualified
        )

        # Its internal procedures see what it declares: what is wrong with that
        # is wrong for them.
        child.issues = list(issues)

        if function:
            self.functions.add(qualified)
            self._declare_result(child, stmt)
            source_kind = "internal_function" if parent.parent else "function"

        routine = Routine(
            child,
            arguments,
            find_part(node, "Execution_Part"),
            qualified,
            issues,
            source_kind,
        )
        if not function:
            self.routines[qualified] = routine
        self.numerical_helpers[qualified] = routine
        self._register_internal(child, node)

    def _declare_result(self, scope: Scope, stmt: Base) -> None:
        """
        Declare the result of a function whose type its FUNCTION statement
        gives.

        For ``real(8) function norm(x)`` it is the variable ``norm``, a REAL
        of kind 8. A function whose statement gives no type, or whose scope
        declares the result itself, gets nothing here.
        """
        prefix_type = next(
            (
                item
                for item in list_children(read_header_prefix(stmt))
                if kind_of(item) == "Intrinsic_Type_Spec"
            ),
            None,
        )
        result = get_result_name(stmt)
        if prefix_type is None or result in scope.bindings:
            return

        base, width = _read_declared_type(prefix_type, scope)
        binding = Binding(
            result,
            scope.qualified + "::" + result,
            base,
            width,
            0,
            declaring_scope=scope,
        )
        scope.bindings[result] = binding
        if (kind := find_kind_selector(prefix_type)) is not None:
            self.kind_expressions.append(KindSelector(binding, scope, kind))

    def _register_program(self, filename: Path, node: Base) -> None:
        """
        Retain an original named main frame for metadata and call ownership.
        """
        statement = find_part(node, "Program_Stmt")
        ending = find_part(node, "End_Program_Stmt")

        # Optional ownership metadata must not reject an unrelated legal main
        # frame that this first named-program slice cannot authenticate.
        if statement is None or ending is None:
            return

        name = str(statement.items[1]).lower()
        if ending.items[1] is not None and str(ending.items[1]).lower() != name:
            return

        _attach_execution_directives(node)
        qualified = f"{_PROGRAM}::{name}"
        if qualified in self.routines or qualified in self.functions:
            raise CompilationError(
                "duplicate original program source " + qualified
            )

        scope = Scope(_PROGRAM, filename, node)
        scope.qualified = qualified
        issues = self._read_specification(scope, (), qualified)
        scope.issues = list(issues)

        # Main-program variables have SAVE duration; this supplies neither
        # allocation presence nor an initial payload definition.
        for binding in scope.bindings.values():
            if "parameter" not in binding.attributes:
                binding.attributes |= {"save"}

        issues.append(
            "original program frame supplies metadata/ownership only; no numerical or execution authority"
        )
        routine = Routine(
            scope,
            (),
            find_part(node, "Execution_Part"),
            qualified,
            issues,
            "program",
        )
        self.routines[qualified] = routine
        self.numerical_helpers[qualified] = routine
        self._register_internal(scope, node)

    def _register_internal(self, parent: Scope, node: Base) -> None:
        for child in list_children(find_part(node, "Internal_Subprogram_Part")):
            if kind_of(child) in _SUBPROGRAMS:
                self._register_procedure(parent, child, source_kind="internal")

    @cached_property
    def exception_observers(self) -> tuple[str, ...]:
        """
        Who calls the intrinsic procedures that read the IEEE exception flags,
        as ``<procedure> calls <name>``.

        Device arithmetic does not publish the CPU exception flags. Until that
        effect can be represented, even an observer in another configured caller
        conservatively prevents admission of new numerical closures. A user
        procedure with the same spelling is not an intrinsic observer.
        """
        observers: list[str] = []
        for qualified, routine in {
            **self.routines,
            **self.numerical_helpers,
        }.items():
            for node in walk(routine.execution):
                if (
                    kind_of(node) != "Call_Stmt"
                    or kind_of(node.items[0]) != "Name"
                ):
                    continue

                for target in self._list_candidates(
                    routine.scope, node.items[0]
                ):
                    if _find_ieee_procedure(target) in _IEEE_OBSERVERS:
                        observers.append(qualified + " calls " + target)
        return tuple(sorted(set(observers)))

    def _read_specification(
        self,
        scope: Scope,
        arguments: Sequence[str] = (),
        qualified: str | None = None,
    ) -> list[str]:
        """
        Read the declarations of a scope's specification part into the scope.

        Returns what of it is not understood, as issues. ``arguments`` are the
        names of the dummy arguments of the scope's procedure, and
        ``qualified`` is the identity of the procedure or construct, None for
        a module.
        """
        spec = find_part(scope.node, "Specification_Part")
        scope.kinds = KindScope(
            spec, scope.parent.kinds if scope.parent else None
        )
        issues: list[str] = []
        scope.imports = [
            item
            for item in self.resolver.find_scope_names(scope.node).imports
            if not self.resolver.means_intrinsic_module(item)
        ]
        scope.access = read_access(scope.node)
        for node in list_children(spec):
            name = kind_of(node)
            if name == "Use_Stmt":
                self._register_ieee_use(scope, read_use_statement(node))
            elif name == "Interface_Block":
                if not _register_interface(scope, node):
                    issues.append("non-module generic interface is unavailable")
            elif name == "Procedure_Declaration_Stmt":
                if not _register_procedure_declaration(scope, node, arguments):
                    issues.append(
                        "procedure association or initialization requires source proof"
                    )
            elif name == "External_Stmt":
                names = {
                    str(item).lower() for item in list_children(node.items[-1])
                }
                scope.externals.update(names)
                scope.procedure_arguments.update(names.intersection(arguments))
            elif name == "Type_Declaration_Stmt":
                self._declare(scope, node, arguments, qualified)
            elif name not in {
                "Access_Stmt",
                "Implicit_Part",
                "Comment",
                "Derived_Type_Def",
            }:
                issues.append(f"specification effect unavailable: {name}")

        register_types(scope, spec)
        return issues

    def _register_ieee_use(self, scope: Scope, use: UseStatement) -> None:
        """
        Register the routines that a USE statement of an IEEE module brings
        into a scope.

        What the USE statement of any other module brings, the resolver
        answers (see ``Scope.imports``).
        """
        if use.module not in _IEEE_USED:
            return
        if not self.resolver.means_intrinsic_module(use):
            return

        # Standard intrinsic modules do not export mutable user storage which
        # could shadow a host capture.
        # Their calls still require explicit numerical/effect support below.
        for item in use.items:
            identity = "::".join((_INTRINSIC, use.module, item.remote))
            previous = scope.intrinsic_procedures.get(item.local)
            if (
                previous is not None
                and previous != identity
                and (
                    _find_ieee_export(previous) is None
                    or _find_ieee_export(previous)
                    != _find_ieee_export(identity)
                )
            ):
                scope.ambiguous_imports.add(item.local)
            scope.intrinsic_procedures[item.local] = identity
        if not use.only:
            scope.intrinsic_wildcards.add(use.module)

    def _declare(
        self,
        scope: Scope,
        node: Base,
        arguments: Sequence[str],
        qualified: str | None,
    ) -> None:
        """
        Bind the entities of a type declaration statement in a scope.

        The resource of a variable is ``argument::name`` for a dummy argument,
        one of the names in ``arguments``. For any other variable it is
        ``qualified::name``, or ``module::name`` where ``qualified`` is None.
        """
        dtype, attrs, entities = node.items
        intrinsic = kind_of(dtype) == "Intrinsic_Type_Spec"
        base, width = (
            _read_declared_type(dtype, scope)
            if intrinsic
            else (str(dtype).lower(), None)
        )
        attrs = tuple(list_children(attrs))
        flags = frozenset(str(a).split("(")[0].lower() for a in attrs)
        dimension = next(
            (a.items[1] for a in attrs if kind_of(a) == "Dimension_Attr_Spec"),
            None,
        )
        intent = next(
            (
                str(a.items[1]).lower()
                for a in attrs
                if kind_of(a) == "Intent_Attr_Spec"
            ),
            None,
        )
        for entity in entities.items:
            variable, shape, _, initializer = entity.items
            variable = str(variable).lower()
            shape = shape if shape is not None else dimension
            dimensions = (
                tuple(list_children(shape.items[0])) + (shape,)
                if shape is not None and kind_of(shape) == "Assumed_Size_Spec"
                else tuple(list_children(shape))
            )
            lower_nodes = tuple(
                d.items[1] if kind_of(d) == "Assumed_Size_Spec" else d.items[0]
                for d in dimensions
            )
            lowers = tuple(
                str(lower) if lower is not None else "1"
                for lower in lower_nodes
            )
            persistent = "save" in flags or (
                initializer is not None and "parameter" not in flags
            )
            attributes = flags | ({"save"} if persistent else set[str]())
            root = (
                f"{_ARGUMENT}::{variable}"
                if variable in arguments
                else f"{qualified}::{variable}"
                if qualified
                else f"{scope.module}::{variable}"
            )
            binding = Binding(
                variable,
                root,
                base,
                width,
                len(dimensions),
                intent,
                frozenset(attributes),
                lowers,
                lower_nodes,
                dimensions,
                declaring_scope=scope,
            )
            scope.bindings[variable] = binding
            if intrinsic and (kind := find_kind_selector(dtype)) is not None:
                self.kind_expressions.append(KindSelector(binding, scope, kind))

    # Whether a module makes one of its names accessible, under the name
    # consumers call it by.
    _exported = staticmethod(is_exported)

    def _find_binding(self, scope: Scope, name: Base | str) -> Binding | None:
        """
        Find the variable that a name or a component reference means in a scope.

        Returns None where it means no variable that can be followed.
        """
        if kind_of(name) == "Data_Ref":
            return resolve_binding(self, scope, name)
        return self.variables.resolve(scope, str(name).lower())

    def _list_candidates(
        self,
        scope: Scope,
        name: Base | str,
        visited: frozenset[_Visited] = frozenset(),
    ) -> list[str]:
        """
        List the identities of the procedures that a name may mean in a scope.

        For a module subroutine ``take`` of the module ``m`` it is
        ``["m::take"]``, and for a generic name there is one identity per
        specific procedure. The list is empty where the name means a variable
        or nothing that is known.

        ``visited`` holds the lookups that led to this one, so that a lookup
        through modules that use each other ends.
        """
        name = str(name).lower()
        key = _Visited(scope.module, id(scope), name)
        if key in visited:
            return []

        if name in scope.bindings or name in scope.hidden:
            return []

        if name in scope.procedure_arguments:
            # Propagate a noncallable/unresolved declaration through USE and
            # reexports.
            # An empty result would permit a caller to fall back to a
            # same-spelling host or external implementation accidentally.
            return [
                "::".join(
                    (
                        _UNRESOLVED,
                        getattr(scope, "qualified", scope.module),
                        name,
                    )
                )
            ]

        if name in scope.intrinsic_procedures:
            return [scope.intrinsic_procedures[name]]

        if name in scope.procedures:
            return [scope.procedures[name]]

        # A USE statement that renames the name brings it under the new one
        # alone (Fortran 2018, 14.2.2).
        wildcards = [
            brought.module
            for brought in list_brought_from(
                self.resolver.find_scope_names(scope.node).imports, name
            )
            if not brought.listed
            and brought.module in scope.intrinsic_wildcards
        ]
        if name in IEEE_NAMES and wildcards:
            return ["::".join((_INTRINSIC, sorted(wildcards)[0], name))]

        external = f"{_EXTERNAL}::{name}"
        if name in scope.externals:
            return (
                [external]
                if external in self.routines or external in self.functions
                else []
            )

        if name in scope.generics:
            return [m + "::" + p for m, p in scope.generics[name]]

        # A name that the scope names as nothing above, such as an array that
        # only a DIMENSION statement declares, means no routine that is known.
        names = self.resolver.find_scope_names(scope.node)
        if names.mentions(name):
            return []

        sources = list_use_sources(scope, name)
        if sources is None:
            return []

        found: list[str] = []
        for brought in sources:
            module, remote = brought.module, brought.original_name
            if module not in self.modules:
                if not brought.listed and self.resolver.may_bring_any_name(
                    brought
                ):
                    return []

                found.append(module + "::" + remote)
                continue

            # An included file may make the name private, or declare it.
            if self.resolver.find_scope_names(
                self.modules[module].node
            ).includes:
                return []

            if not is_exported(self.modules[module], remote):
                if brought.listed:
                    return []
                continue

            found += self._list_candidates(
                self.modules[module], remote, visited | {key}
            )

        if found:
            return sorted(set(found))
        if names.includes:
            return []

        if scope.parent is not None:
            return self._list_candidates(scope.parent, name, visited | {key})
        return (
            [external]
            if external in self.routines or external in self.functions
            else []
        )

    def find_resource_identity_boundary(self, binding: Binding) -> str | None:
        """
        Find why the resource of a binding does not identify its storage.

        The resources of dummy arguments begin with ``argument::``, and so do
        those of the variables of a module named ``argument``: such a variable
        gets the reason. Returns None for any other binding.
        """
        module = self.modules.get(_ARGUMENT)
        if module is not None and any(
            binding is value for value in module.bindings.values()
        ):
            return (
                "source module name argument collides with canonical dummy resources: "
                + binding.root
            )
        return None

    def _has_unknown_exports(self, scope: Scope | None) -> bool:
        # A USE statement or an INCLUDE line may bring a routine of an
        # intrinsic's name that the sources do not show.
        # A known local argument says nothing about which implementation of
        # SUM/SIZE/etc. was invoked.
        while scope is not None:
            names = self.resolver.find_scope_names(scope.node)
            if names.includes or self.resolver.may_bring_unknown_names(
                scope.imports
            ):
                return True
            scope = scope.parent
        return False
