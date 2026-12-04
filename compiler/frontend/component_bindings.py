"""Original-source identities for fixed fields and lexical ASSOCIATE aliases.

This provider never replaces source declarations or evaluates selectors.  A
numeric leaf identifies storage in its original object; unsupported siblings do
not change the proof for that leaf.  Array-valued objects, dynamic components
and expression selectors deliberately retain an explicit source boundary.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypedDict, overload

from fparser.two import Fortran2003
from fparser.two.utils import Base

from compiler.frontend.syntax import children_of, declared_type, kind_of
from compiler.ir import CompilationError, SourceLocation
from compiler.ir.integers import fits_integer

if TYPE_CHECKING:
    from compiler.frontend.source_effects import Binding, BindingRecord, Routine, Scope, SourceEffects

# A component declaration of a derived type: its type specification, its attributes and its entity.
_Member = tuple[Base, tuple[Base, ...], Base]


class ComponentAccessUnsupported(CompilationError):
    """A selector syntax support limit, never source or budget authority."""


class ComponentStorageUnsupported(CompilationError):
    """Fixed payload layout is unavailable; no storage-read proof is implied."""


@dataclass(frozen=True)
class ComponentSchema:
    name: str
    scope: Scope = field(compare=False, repr=False)
    node: Base = field(compare=False, repr=False)
    members: dict[str, _Member] = field(compare=False, repr=False)
    private: bool = False
    reason: str | None = None
    # The type this one extends: its components come first in an object, and are named like the type's own.
    parent: str | None = None


class ComponentAccessRecord(TypedDict):
    """What ``ComponentAccess.public`` reports of an access."""

    resource: str
    object_resource: str
    component_path: list[str]
    source_selector: str
    descriptor: BindingRecord
    evaluation: str


@dataclass(frozen=True)
class ComponentAccess:
    binding: Binding = field(compare=False, repr=False)
    root_binding: Binding = field(compare=False, repr=False)
    selector: Base = field(compare=False, repr=False)
    path: tuple[str, ...] = ()
    indices: tuple[Base, ...] = field(default=(), compare=False, repr=False)

    def public(self) -> ComponentAccessRecord:
        return {"resource": self.binding.root, "object_resource": self.root_binding.root,
                "component_path": list(self.path), "source_selector": str(self.selector),
                "descriptor": self.binding.public(),
                "evaluation": "original reached source point; no selector evaluation during analysis"}


def register_types(analysis: SourceEffects, scope: Scope, spec: Base | None) -> None:
    """Retain schemas, including unsupported fields, without global rejection."""
    schemas: dict[str, ComponentSchema] = {}
    for node in children_of(spec):
        if kind_of(node) != "Derived_Type_Def":
            continue
        header = next((item for item in children_of(node) if kind_of(item) == "Derived_Type_Stmt"), None)
        if header is None:
            continue
        attributes, name, parameters = header.items
        name = str(name).lower()
        flags = tuple(str(item).lower() for item in children_of(attributes))
        if "public" in flags or "private" in flags:
            scope.access.setdefault(name, "public" in flags)
        reason = "parameterized derived types require a complete field-layout proof" if parameters is not None else None
        extended = next((re.fullmatch(r"extends\s*\(\s*(\w+)\s*\)", flag) for flag in flags
                         if flag.startswith("extends")), None)
        members: dict[str, _Member]
        members, private = {}, False
        for part in children_of(node):
            if kind_of(part) in {"Private_Components_Stmt", "Private_Stmt"}:
                private = True
            if kind_of(part) != "Component_Part":
                continue
            for declaration in children_of(part):
                if kind_of(declaration) in {"Private_Components_Stmt", "Private_Stmt"}:
                    private = True
                elif kind_of(declaration) == "Data_Component_Def_Stmt":
                    dtype, attrs, entities = declaration.items
                    for entity in children_of(entities):
                        member = str(entity.items[0]).lower()
                        if member in members:
                            reason = "duplicate derived component declaration: " + member
                        members[member] = (dtype, tuple(children_of(attrs)), entity)
        schemas[name] = ComponentSchema(name, scope, node, members, private, reason,
                                        extended.group(1) if extended else None)
    scope.component_types = schemas


def _schema(analysis: SourceEffects, scope: Scope, name: str,
            visited: frozenset[tuple[int, str]] = frozenset()) -> ComponentSchema | None:
    name = name.lower()
    key = id(scope), name
    if key in visited:
        return None
    local = getattr(scope, "component_types", {}).get(name)
    if local is not None:
        return local
    found: list[ComponentSchema] = []
    sources = analysis.use_sources(scope, name)
    if sources is None:
        return None
    for module, remote in sources:
        owner = analysis.modules.get(module)
        if owner is None:
            return None
        if not analysis._exported(owner, remote):
            if name in scope.imports and scope.imports[name] == (module, remote):
                return None
            continue
        result = _schema(analysis, owner, remote, visited | {key})
        if result is not None:
            found.append(result)
    choices = {id(item.node): item for item in found}
    if choices:
        return next(iter(choices.values())) if len(choices) == 1 else None
    return _schema(analysis, scope.parent, name, visited | {key}) if scope.parent else None


def declaring(schema: ComponentSchema, member: str, resolve: Callable[[Scope, str], ComponentSchema | None]
              ) -> tuple[ComponentSchema, _Member] | None:
    """The type that declares a component of a type, the type itself or one it extends, and the declaration.

    ``resolve`` gives the type a name means in a scope. None where no type of
    the line declares the component, or where one of them is not known whole.
    """
    seen: set[int] = set()
    current: ComponentSchema | None = schema
    while current is not None and not current.reason and id(current.node) not in seen:
        seen.add(id(current.node))
        if member in current.members:
            return current, current.members[member]
        current = resolve(current.scope, current.parent) if current.parent else None
    return None


def _typename(dtype: Base | str) -> str | None:
    match = re.fullmatch(r"type\s*\(\s*([a-z][a-z0-9_]*)\s*\)", str(dtype).lower())
    return match.group(1) if match else None


def _classname(dtype: Base | str) -> str | None:
    match = re.fullmatch(r"class\s*\(\s*([a-z][a-z0-9_]*)\s*\)", str(dtype).lower())
    return match.group(1) if match else None


def array_components(analysis: SourceEffects, scope: Scope, owner: Binding, consumer_scope: Scope) -> list[Binding]:
    """The arrays of numbers that a scalar object of derived type holds as components, to any depth.

    Whoever is handed the object, or assigns it, may reach each of them: an
    allocatable array of its own, or one of fixed size inside the object or
    inside an object that is a component. Those behind a pointer or inside an
    allocatable or array-valued component are not found this way.
    """
    found: list[Binding] = []

    def visit(parent: Binding, defining: Scope, name: str, depth: int) -> None:
        typename = _typename(parent.dtype) or (_classname(parent.dtype) if not depth else None)
        schema = _schema(analysis, defining, typename) if typename else None
        seen: set[int] = set()
        while schema is not None and not schema.reason and id(schema.node) not in seen and depth < 4:
            seen.add(id(schema.node))
            for member in schema.members:
                try:
                    binding, inner = _field_binding(analysis, defining, parent, member, Fortran2003.Name(member),
                                                    consumer_scope=consumer_scope, allocated=True)
                except CompilationError:
                    continue
                binding.name = name + "%" + member
                if binding.rank and binding.dtype in {"real", "integer", "logical"}:
                    found.append(binding)
                elif not binding.rank and _typename(binding.dtype):
                    visit(binding, inner, binding.name, depth + 1)
            schema = _schema(analysis, schema.scope, schema.parent) if schema.parent else None

    if not owner.rank and not owner.attributes & {"pointer", "allocatable", "optional"}:
        visit(owner, owner.declaring_scope or scope, owner.name, 0)
    return found


def declaring_type(analysis: SourceEffects, scope: Scope, dtype: Base | str, member: str) -> str | None:
    """The name of the type that declares a component of a derived type: the type itself or one it extends."""
    typename = _typename(dtype) or _classname(dtype)
    schema = _schema(analysis, scope, typename) if typename else None
    found = declaring(schema, member, lambda owner, name: _schema(analysis, owner, name)) if schema is not None else None
    return found[0].name if found is not None else None


def member_of(analysis: SourceEffects, scope: Scope, dtype: Base | str, member: str
              ) -> tuple[str, frozenset[str], int, Scope] | None:
    """A component of a derived type: its type, attributes and rank, and the scope that defines the type.

    None where the sources do not say. Unlike a binding, this is also there
    for a pointer or an allocatable component.
    """
    typename = _typename(dtype) or _classname(dtype)
    schema = _schema(analysis, scope, typename) if typename else None
    found = declaring(schema, member, lambda owner, name: _schema(analysis, owner, name)) if schema is not None else None
    if found is None:
        return None
    schema, (declared, attributes, entity) = found
    flags = frozenset(str(item).split("(")[0].strip().lower() for item in attributes)
    shape = entity.items[1] if entity.items[1] is not None else next(
        (item for item in attributes if str(item).lower().startswith("dimension")), None)
    return str(declared).lower(), flags, 0 if shape is None else str(shape).count(",") + 1, schema.scope


def _field_binding(analysis: SourceEffects, scope: Scope, parent: Binding, member: str, node: Base, *,
                   consumer_scope: Scope, allocated: bool = False) -> tuple[Binding, Scope]:
    """The binding of a component of ``parent``, and the scope that defines its type.

    With ``allocated``, the component may be an allocatable array of numbers:
    an array of its own, with a descriptor in the object, that is there or
    not and has the bounds it was allocated with. Its binding says so like
    that of any allocatable array.
    """
    from compiler.frontend.source_effects import Binding

    typename = _typename(parent.dtype)
    if typename is None and getattr(analysis, "element_fields", False) and not parent.rank \
            and not hasattr(parent, "component_object"):
        # A polymorphic dummy has the components of its declared type, whatever else its object holds.
        typename = _classname(parent.dtype)
    schema = _schema(analysis, scope, typename) if typename else None
    if schema is None:
        raise CompilationError("source component type is unavailable or ambiguous: " + str(parent.dtype))
    if schema.reason:
        raise CompilationError(schema.reason)
    found = declaring(schema, member, lambda owner, name: _schema(analysis, owner, name))
    if found is None:
        raise CompilationError("source component declaration is unavailable: " + member)
    schema, (dtype, attributes, entity) = found
    flags = frozenset(str(item).split("(")[0].lower() for item in attributes)
    if (schema.private or "private" in flags) and consumer_scope.module != schema.scope.module:
        raise CompilationError("source component is private in its defining module: " + member)
    deferred = allocated and "allocatable" in flags and kind_of(dtype) == "Intrinsic_Type_Spec"
    if flags & {"pointer", "volatile", "asynchronous"} or "allocatable" in flags and not deferred:
        raise ComponentStorageUnsupported("source component association or lifetime is uncertain: " + member)
    if kind_of(dtype) == "Intrinsic_Type_Spec":
        if str(dtype.items[0]).lower() not in {"real", "integer", "logical", "double precision"}:
            raise CompilationError("source component requires fixed numeric storage: " + member)
        try:
            base, width = declared_type(dtype, schema.scope.kinds, SourceLocation(str(scope.path)))
        except CompilationError as error:
            raise CompilationError("source component kind is not fixed: " + member) from error
        if (base, width) not in {("real", 4), ("real", 8), ("integer", 4), ("integer", 8),
                                 ("logical", 1), ("logical", 4)}:
            raise CompilationError("unsupported source component numeric kind: " + member)
    elif _typename(dtype):
        base, width = str(dtype).lower(), None
    else:
        raise CompilationError("source component requires nonpolymorphic fixed storage: " + member)
    dimension = next((item.items[1] for item in attributes if kind_of(item) == "Dimension_Component_Attr_Spec"), None)
    shape = entity.items[1] if entity.items[1] is not None else dimension
    axes = tuple(children_of(shape))
    lowers: list[str] = []
    for axis in axes:
        if deferred and kind_of(axis) == "Deferred_Shape_Spec":
            lowers.append("1")
            continue
        if kind_of(axis) != "Explicit_Shape_Spec":
            raise CompilationError("source component requires fixed explicit extents: " + member)
        lower, upper = axis.items
        try:
            lo = 1 if lower is None else schema.scope.constant(lower)
            hi = schema.scope.constant(upper)
        except CompilationError as error:
            raise CompilationError("source component extents are not fixed: " + member) from error
        if not fits_integer(lo) or not fits_integer(hi):
            raise CompilationError("source component bounds exceed supported INTEGER ABI: " + member)
        lowers.append(str(lo))
    if len(axes) > 4 or deferred and not axes:
        raise CompilationError("source component rank exceeds supported layout: " + member)
    inherited = parent.attributes & {"save", "target", "contiguous", "intent"}
    binding = Binding(str(node).lower(), parent.root + "%" + member, base, width, len(axes), parent.intent,
                      frozenset(flags | inherited), tuple(lowers), tuple(axis.items[0] for axis in axes), axes)
    binding.component_object = getattr(parent, "component_object", parent)
    return binding, schema.scope


def _list(analysis: SourceEffects, scope: Scope, element: Base, member: str) -> Binding:
    """``table(i, j)%list``: the rank-one array of derived type that one element of a table has for itself.

    A pointer associates the list with an array, or it is allocated for the
    element. It is an array of derived type like any other, and is bound
    by where it stands in memory when an entry is called; which array that is
    depends on the subscripts, which are part of the binding's names. The
    ``list`` attribute tells consumers so: they see to it that the subscripts
    stay as they are while the list is used, and that nothing is written
    where another name may reach.
    """
    from compiler.frontend.source_effects import Binding

    table = analysis._binding(scope, element.items[0])
    subscripts = tuple(children_of(element.items[1]))
    unsupported = ComponentAccessUnsupported(
        "source component needs one element of a rank-one array of derived type: " + str(element) + " % " + member)
    if table is None or table.rank != len(subscripts) or hasattr(table, "component_object") \
            or any(kind_of(item) not in {"Name", "Int_Literal_Constant"} for item in subscripts):
        raise unsupported
    if table.attributes & {"pointer", "optional", "volatile", "asynchronous"}:
        raise CompilationError("source component object association or lifetime is uncertain: " + table.root)
    typename = _typename(table.dtype)
    schema = _schema(analysis, table.declaring_scope or scope, typename) if typename else None
    found = declaring(schema, member, lambda owner, name: _schema(analysis, owner, name)) if schema is not None else None
    if found is None:
        raise unsupported
    schema, (dtype, attributes, entity) = found
    flags = frozenset(str(item).split("(")[0].strip().lower() for item in attributes)
    dimension = next((item.items[1] for item in attributes if kind_of(item) == "Dimension_Component_Attr_Spec"), None)
    axes = tuple(children_of(entity.items[1] if entity.items[1] is not None else dimension))
    if len(axes) != 1 or not flags & {"pointer", "allocatable"} or flags & {"volatile", "asynchronous"} \
            or _typename(dtype) is None:
        raise unsupported
    if (schema.private or "private" in flags) and scope.module != schema.scope.module:
        raise CompilationError("source component is private in its defining module: " + member)
    selected = "(" + ", ".join(str(item).lower() for item in subscripts) + ")%" + member
    return Binding(table.name + selected, table.root + selected, str(dtype).lower(), None, 1, table.intent,
                   frozenset((flags & {"pointer", "allocatable"}) | {"list"} | (table.attributes & {"save", "target"})),
                   ("1",), (None,), axes, declaring_scope=schema.scope)


def _element_field(analysis: SourceEffects, scope: Scope, node: Base) -> ComponentAccess:
    """``objects(i)%field``: one numeric field of the elements of a rank-one array of derived type.

    The field of all elements is one array resource, ``objects%field``, with the
    shape and bounds of ``objects``. Its storage is strided through the array of
    structures, which the ``element_field`` attribute tells consumers. A field
    that is itself a vector of fixed size, ``objects(i)%vector`` or one element
    of it, ``objects(i)%vector(k)``, is an array of two axes: the vector's
    first, then that of ``objects``. The array of derived type may be the list
    of one element of a table, ``table(i, j)%objects`` (see ``_list``).
    """
    from dataclasses import replace

    *selector, reference, member = node.items
    # The element of a vector field that the reference selects, where it selects one.
    selected: tuple[Base, ...] = ()
    if kind_of(member) == "Part_Ref":
        member, selected = member.items[0], tuple(children_of(member.items[1]))
    root = _list(analysis, scope, selector[0], str(reference.items[0]).lower()) if selector \
        else analysis._binding(scope, reference.items[0])
    if root is None:
        raise CompilationError("source component object is unresolved: " + str(reference.items[0]))
    indices = tuple(children_of(reference.items[1]))
    if root.rank != 1 or len(indices) != 1 or kind_of(indices[0]) == "Subscript_Triplet":
        raise ComponentAccessUnsupported("source component needs one element of a rank-one array of derived type: "
                                         + str(node))
    if root.attributes & {"optional", "volatile", "asynchronous"} or "pointer" in root.attributes and not selector:
        raise CompilationError("source component object association or lifetime is uncertain: " + root.root)
    field_binding, field_scope = _field_binding(analysis, root.declaring_scope or scope, root, str(member).lower(),
                                                node, consumer_scope=scope)
    numeric = (field_binding.dtype, field_binding.kind)
    vector = field_binding.rank == 1 and numeric in {("real", 4), ("real", 8), ("integer", 4)} \
        and len(selected) <= 1 and not any(kind_of(item) == "Subscript_Triplet" for item in selected)
    if not vector and (field_binding.rank or selected or numeric not in {("real", 4), ("real", 8), ("integer", 4),
                                                                         ("logical", 4)}):
        raise ComponentStorageUnsupported("an element field needs a REAL, default INTEGER or default LOGICAL "
                                          "component that is a scalar or, but for LOGICAL, a vector: " + str(node))
    # A vector field has its own axis ahead of the objects': every element of it, or the one selected.
    own = (field_binding.lower_bounds, field_binding.lower_bound_nodes, field_binding.shape_nodes) if vector \
        else ((), (), ())
    binding = replace(field_binding, name=root.name + "%" + str(member).lower(), rank=root.rank + len(own[0]),
                      attributes=frozenset((field_binding.attributes | {"element_field"}) - {"allocatable"}),
                      lower_bounds=(*own[0], *root.lower_bounds), lower_bound_nodes=(*own[1], *root.lower_bound_nodes),
                      shape_nodes=(*own[2], *root.shape_nodes))
    binding.component_object = root
    if vector and not selected:
        upper = field_scope.constant(field_binding.shape_nodes[0].items[1])
        selected = (Fortran2003.Subscript_Triplet(f"{field_binding.lower_bounds[0]}:{upper}"),)
    return ComponentAccess(binding, root, node, (str(member).lower(),), (*selected, *indices))


def component_access(analysis: SourceEffects, scope: Scope, node: Base) -> ComponentAccess | None:
    """What a component reference (a ``Data_Ref``) accesses; None for any other node."""
    if kind_of(node) != "Data_Ref":
        return None
    return _component_access(analysis, scope, node)


def _component_access(analysis: SourceEffects, scope: Scope, node: Base) -> ComponentAccess:
    """What a ``Data_Ref`` accesses."""
    parts = tuple(node.items)
    if (getattr(analysis, '_native_metadata', False) and parts and kind_of(parts[0]) == 'Part_Ref'):
        from compiler.frontend.native_metadata import access
        return access(analysis, scope, node)
    # Resident entries bind a field of every element as one array; other consumers keep the boundary.
    if (getattr(analysis, "element_fields", False) and len(parts) in {2, 3}
            and all(kind_of(part) == "Part_Ref" for part in parts[:-1]) and kind_of(parts[-1]) in {"Name", "Part_Ref"}
            and all(kind_of(part.items[0]) == "Name" for part in parts[:-1])):
        if len(parts) == 2 and kind_of(parts[1]) == "Name":
            # ``table(i, j)%list``, named whole to ask for its size, where the component is such a list.
            try:
                whole = _list(analysis, scope, parts[0], str(parts[1]).lower())
            except CompilationError:
                whole = None
            if whole is not None:
                return ComponentAccess(whole, whole, node, (str(parts[1]).lower(),))
        return _element_field(analysis, scope, node)
    if len(parts) < 2 or kind_of(parts[0]) != "Name":
        raise ComponentAccessUnsupported("source component needs one scalar variable object: " + str(node))
    root = analysis._binding(scope, parts[0])
    if root is None:
        raise CompilationError("source component object is unresolved: " + str(parts[0]))
    if root.rank or root.attributes & {"pointer", "allocatable", "optional", "volatile", "asynchronous"}:
        raise CompilationError("source component object association or lifetime is uncertain: " + root.root)
    # USE may import only the object, with several renamed re-exports. Its
    # declared type need not be visible (and can be shadowed) at the use site.
    # Resolve the type in the original declaration's scope, while retaining
    # the consumer scope for private-component access checks.
    path: list[str]
    indices: tuple[Base, ...]
    current, defining_scope, path, indices = root, root.declaring_scope or scope, [], ()
    for index, part in enumerate(parts[1:], 1):
        if current.rank:
            raise CompilationError("array-valued derived component needs an explicit element mapping")
        if kind_of(part) == "Name":
            member = str(part).lower()
        elif kind_of(part) == "Part_Ref" and index == len(parts) - 1:
            member = str(part.items[0]).lower()
            indices = tuple(children_of(part.items[1]))
        else:
            raise CompilationError("source component selector needs a fixed field path: " + str(node))
        # The last component may be an allocatable array, where entries bind arrays by where they stand.
        current, defining_scope = _field_binding(
            analysis, defining_scope, current, member, node, consumer_scope=scope,
            allocated=index == len(parts) - 1 and getattr(analysis, "element_fields", False))
        path.append(member)
    if indices and (not current.rank or len(indices) != current.rank):
        raise CompilationError("source component subscript rank differs from its declaration")
    current.name = "%".join(str(part.items[0] if kind_of(part) == "Part_Ref" else part).lower()
                            for part in parts)
    return ComponentAccess(current, getattr(root, "component_object", root), node, tuple(path), indices)


def resolve_binding(analysis: SourceEffects, scope: Scope, node: Base) -> Binding | None:
    access = component_access(analysis, scope, node)
    return access.binding if access is not None else None


@overload
def source_scope_for(analysis: SourceEffects, node: Base, default: Scope) -> Scope: ...
@overload
def source_scope_for(analysis: SourceEffects, node: Base, default: None = None) -> Scope | None: ...
def source_scope_for(analysis: SourceEffects, node: Base, default: Scope | None = None) -> Scope | None:
    registered = analysis._source_scopes.get(id(node))
    return registered if registered is not None else default


def register_associates(analysis: SourceEffects, routine: Routine) -> None:
    """Index lexical scopes; an ASSOCIATE with a selector that is not a plain scalar variable gets none."""
    from compiler.frontend.source_effects import Scope

    def visit(node: Base, scope: Scope, path: tuple[int, ...]) -> None:
        analysis._source_scopes[id(node)] = scope
        if kind_of(node) == "Block_Construct":
            child = Scope(scope.module, scope.path, node, scope)
            child.qualified = routine.qualified + "$block:" + ".".join(map(str, path))
            start = len(analysis.kind_expressions)
            child.issues = analysis._specification(child, qualified=child.qualified)
            analysis._import_kinds(child)
            for binding, owner, selector in analysis.kind_expressions[start:]:
                try:
                    binding.kind = owner.constant(selector)
                except CompilationError:
                    binding.kind = None
            entered = False
            for index, item in enumerate(children_of(node)):
                if kind_of(item) == "Block_Stmt":
                    visit(item, scope, (*path, index))
                    entered = True
                else:
                    visit(item, child if entered else scope, (*path, index))
            return
        if kind_of(node) == "Associate_Construct":
            header = next((item for item in children_of(node) if kind_of(item) == "Associate_Stmt"), None)
            child = Scope(scope.module, scope.path, node, scope, kinds=scope.kinds)
            child.qualified = routine.qualified + "$associate:" + ".".join(map(str, path))
            child.component_types = {}
            try:
                if header is None:
                    raise CompilationError("source ASSOCIATE has no original selector list")
                for association in children_of(header.items[1]):
                    alias, _, selector = association.items
                    alias = str(alias).lower()
                    if kind_of(selector) == "Name":
                        binding = analysis._binding(scope, selector)
                        if binding is None:
                            raise CompilationError("source ASSOCIATE selector is unresolved")
                        access = ComponentAccess(binding, getattr(binding, "component_object", binding), selector)
                    elif kind_of(selector) == "Data_Ref":
                        access = _component_access(analysis, scope, selector)
                    else:
                        raise CompilationError("source ASSOCIATE requires an original scalar variable selector")
                    binding = access.binding
                    if access.indices or binding.rank or binding.attributes & {
                            "pointer", "allocatable", "optional", "volatile", "asynchronous"}:
                        raise CompilationError("source ASSOCIATE selector association or bounds are unsupported")
                    if alias in child.bindings:
                        raise CompilationError("duplicate source ASSOCIATE alias: " + alias)
                    projected = copy(binding)
                    projected.name = alias
                    child.bindings[alias] = projected
                available = True
            except CompilationError:
                available = False
            if available:
                for index, item in enumerate(children_of(node)):
                    # Selector expressions execute in the enclosing scope.
                    visit(item, scope if item is header else child, (*path, index))
                return
            if header is not None:
                # What an alias stands for is not followed here. Inside the construct it resolves to nothing,
                # so a statement that names it is not taken to name what the enclosing scope calls so.
                child.bindings = {}
                child.hidden = {str(association.items[0]).lower() for association in children_of(header.items[1])}
                for index, item in enumerate(children_of(node)):
                    visit(item, scope if item is header else child, (*path, index))
            return
        for index, child in enumerate(children_of(node)):
            if isinstance(child, (Base, tuple, list)) or hasattr(child, "content"):
                visit(child, scope, (*path, index))

    if routine.execution is not None:
        visit(routine.execution, routine.scope, ())


def references(analysis: SourceEffects, scope: Scope, node: Base | None) -> Iterator[tuple[Binding, Base]]:
    """Yield whole resolved references; field names are never variable names. An absent node has none."""
    if node is None:
        return
    scope = source_scope_for(analysis, node, scope)
    kind = kind_of(node)
    if kind == "Data_Ref":
        access = _component_access(analysis, scope, node)
        yield access.binding, node
        for index in access.indices:
            yield from references(analysis, scope, index)
        return
    if kind in {"Name", "Part_Ref"}:
        base = node.items[0] if kind == "Part_Ref" else node
        binding = analysis._binding(scope, base)
        if binding is not None:
            yield binding, node
        if kind == "Part_Ref":
            for index in children_of(node.items[1]):
                yield from references(analysis, scope, index)
        return
    if kind == "Actual_Arg_Spec":
        yield from references(analysis, scope, node.items[1])
        return
    for child in children_of(node):
        if isinstance(child, (Base, tuple, list)) or hasattr(child, "content"):
            yield from references(analysis, scope, child)
