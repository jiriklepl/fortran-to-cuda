"""Rewrite loop nests that only accumulate scalars so that the device can run them.

A nest such as

    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          p = abs(u(i,j,k)) / dx
          umax = max(umax, p)
          if (v(i,j,k) > 0) count = count + 1
        end do
      end do
    end do

leaves nothing behind but ``umax`` and ``count``. No array element records one
iteration's result, so the nest cannot become an ordinary entry. It is replaced
by nests that can, and a few host statements:

* a nest gives each of up to ``SLOTS`` device threads every ``SLOTS``-th
  iteration of the original nest, in the original order, and stores what the
  thread accumulated in one element of a partial-result array;
* a second nest folds those partial results into ``FINAL`` values;
* the host brings the ``FINAL`` values back and folds them into the variables.

A nest of at most ``DIRECT`` iterations skips the middle step: ``FINAL``
threads take every ``FINAL``-th iteration. Nests that directly follow each
other bring their values back in one trip, unless a later one reads what an
earlier one accumulates. So do the nests over the arrays that loops around a
nest choose (``do j``, ``do i``, ``do k = 1, size(faces(i, j)%points)``): the
loops are written again, to start every array's nests before the one trip and
to fold every array's values after it. The original nest stays in place for
the time the values are not on the device.

A variable that a later nest reads does not come back at all: it is kept as
the one element of an array, the final values are folded into it by a nest,
and the scalar statements and the conditions between the nests that only
it decides are written for the device (``_keep_on_device``).

Maximum, minimum, integer sums and logical accumulation give the same result in
any order, so such nests are rewritten wherever they are found. A sum of reals
depends on the order of its terms: it is rewritten only where the source says
the order is free, with an OpenMP ``reduction`` clause (which the preparation
turns into the directive below) or with the directive itself:

    !$fort reduction(+: total) [private(p, q)]

The device order is fixed, so a run repeats its sums exactly, but they differ
in rounding from a serial host sum. A nest in the body of another loop is
rewritten only with the directive, whatever it accumulates: without it the
outer loop may be a nest whose every iteration accumulates for itself. ``private`` names scalars the nest
assigns that carry no value out of it; without it, such a scalar must be
declared in the procedure and not be named again after the nest.

A nest may also sum into elements of an array that its outer loops choose,
beside whatever else it does:

    !$fort reduction(+: profile)
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          profile(k) = profile(k) + flux(i,j,k)
          ...

Each element is the sum of what one iteration of the loop over ``k`` adds, one
term after another: as an entry, the nest would run the two inner loops inside
each of ``nz`` device threads. Where the directive (or the OpenMP clause) says
the order is free, ``lower_element_sums`` sums per iteration of all the loops
but the innermost first, into an array the procedure keeps, and a nest after it
adds those sums to the elements: the device runs one short loop in each of
many threads, twice. The order is fixed, and it is the same on the host.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import NotRequired, TypedDict

from fparser.two.utils import Base, walk

from compiler.frontend.syntax import kind_of, parse_fortran, part_of, required_part
from compiler.resident.procedures import (
    Procedure,
    declarations_end,
    heading_of,
    holds_selected,
    line_span,
    names_in,
    procedures_of,
    renamed_lines,
)
from compiler.scopes.segments import REDUCTION_LINE, collapsed_loops, parse_license

from .anchors import strip_inline_comment

SLOTS = 65536
FINAL = 256
# A nest with at most this many iterations stores FINAL partial results directly.
DIRECT = 65536
# The nests a rewrite writes: SLOTS partial results, their fold into FINAL values, and FINAL partial results
# stored directly.
LOWERED_NESTS = 3


def switch(tag: str, compiled: bool = True) -> str:
    """The declaration of a rewritten reduction that says whether its nests run, as the rewrite writes it."""
    return f"logical, parameter :: {tag}compiled = {'.true.' if compiled else '.false.'}"

_STATEMENTS = {"Nonlabel_Do_Stmt", "End_Do_Stmt", "If_Then_Stmt", "Else_If_Stmt", "Else_Stmt", "End_If_Stmt",
               "If_Stmt", "Assignment_Stmt"}
_OPERATORS = {"+": "+", "-": "+", "max": "max", "min": "min", ".or.": ".or.", ".and.": ".and.",
              "ior": None, "iand": None, "ieor": None, "*": None, ".eqv.": None, ".neqv.": None}


def _declaration(name: str, scope: Base) -> tuple[str, str, bool] | None:
    """``(type text, attribute text, is an array)`` of a variable one scope declares itself, or None."""
    statement = part_of(scope, "Function_Stmt")
    if statement is not None:
        result = str(statement.items[3].items[0] if statement.items[3] is not None else statement.items[1]).lower()
        prefix = statement.items[0]
        typed = next((item for item in getattr(prefix, "items", ()) if kind_of(item) == "Intrinsic_Type_Spec"), None)
        if typed is None and kind_of(prefix) == "Intrinsic_Type_Spec":
            typed = prefix
        if result == name and typed is not None:
            return str(typed), "", False
    specification = part_of(scope, "Specification_Part")
    for node in (specification.content if specification is not None else ()):
        if kind_of(node) != "Type_Declaration_Stmt":
            continue
        dtype, attributes, entities = node.items
        for entity in entities.items:
            if str(entity.items[0]).lower() == name:
                attrs = str(attributes).lower() if attributes is not None else ""
                return str(dtype), attrs, entity.items[1] is not None or "dimension" in attrs
    return None


def _category(dtype: str) -> str | None:
    text = " ".join(dtype.lower().split())
    if text.startswith(("real", "double precision")):
        return "real"
    return {"integer": "integer", "logical": "logical"}.get(text)


def _operator(statement: Base, name: str) -> str | None:
    """How one assignment to ``name`` accumulates, or None when it does something else."""
    value = statement.items[2]
    kind = kind_of(value)
    occurrences = names_in(value).count(name)
    if kind == "Logical_Literal_Constant" and not occurrences:
        return ".or." if str(value).lower() == ".true." else ".and."
    if occurrences != 1:
        return None
    if kind == "Level_2_Expr":
        # name + a - b ...: the variable leads a chain of additions, or closes one addition.
        if kind_of(value.items[2]) == "Name" and str(value.items[2]).lower() == name:
            return "+" if value.items[1] == "+" else None
        node = value
        while kind_of(node) == "Level_2_Expr" and len(node.items) == 3:
            node = node.items[0]
        return "+" if kind_of(node) == "Name" and str(node).lower() == name else None
    if kind == "Intrinsic_Function_Reference" and str(value.items[0]).lower() in {"max", "min"}:
        arguments = getattr(value.items[1], "items", ())
        if any(kind_of(item) == "Name" and str(item).lower() == name for item in arguments):
            return str(value.items[0]).lower()
        return None
    if kind in {"Equiv_Operand", "Or_Operand"} and any(
            kind_of(item) == "Name" and str(item).lower() == name for item in (value.items[0], value.items[2])):
        return str(value.items[1]).lower()
    return None


@dataclass
class _Nest:
    loops: list[tuple[str, ...]]  # (variable, lower, upper, step) texts of the rectangular prefix, outermost first
    body: tuple[int, int]  # first and last line of the innermost prefix loop's body
    reductions: dict[str, tuple[str, str, str]]  # variable -> (operator, category, type text)
    temporaries: dict[str, str]  # scalar the nest assigns -> type text


class _Lowered(TypedDict):
    """The lines that replace one nest, the declarations they need, and the names of its flag and folded results."""

    setup: list[str]
    device: list[str]
    host: list[str]
    bounds: list[str]
    declarations: list[str]
    infinity: bool
    on: str
    indent: str
    finals: list[str]
    folded: list[str]
    nests: int


class _ReductionPlace(TypedDict):
    """A nest that only accumulates scalars: its procedure and first line."""

    procedure: str
    line: int


class KeptReduction(_ReductionPlace):
    """A nest that stays as it is, and why."""

    reason: str


class RewrittenReduction(_ReductionPlace):
    """A rewritten nest: the prefix of the names its rewrite introduced, and the variables it accumulates."""

    tag: str
    variables: list[str]
    # The nest stands in loops that go from array to array, and the values of all the arrays come back at once.
    listed: NotRequired[bool]
    # The variables whose values stay on the device, and the nests the rewrite wrote.
    kept: NotRequired[list[str]]
    nests: NotRequired[int]


ReductionRecord = KeptReduction | RewrittenReduction


def _prefix(nest: Base, assigned: Collection[str]) -> tuple[list[tuple[str, ...]], Base]:
    """The loops of the nest's rectangular prefix, as (variable, lower, upper, step) texts, and the innermost of them.

    A loop with a bound that names something the nest assigns runs inside each
    iteration of the ones around it: the prefix ends before it.
    """
    loops: list[tuple[str, ...]] = []
    node, innermost, bound = nest, nest, set(assigned)
    while True:
        control = required_part(node, "Nonlabel_Do_Stmt").items[1]
        if control is None or control.items[1] is None:
            break
        variable, limits = control.items[1]
        variable = str(variable).lower()
        if any(name in bound for limit in limits for name in names_in(limit)):
            break
        loops.append((variable, *(str(limit) for limit in limits), *(["1"] if len(limits) == 2 else [])))
        innermost = node
        bound.add(variable)
        inner = [item for item in node.content if kind_of(item) not in {"Comment", "Nonlabel_Do_Stmt", "End_Do_Stmt"}]
        if len(inner) != 1 or kind_of(inner[0]) != "Block_Nonlabel_Do_Construct":
            break
        node = inner[0]
    return loops, innermost


def _compact(node: Base | str) -> str:
    return "".join(str(node).lower().split())


def _analyse(nest: Base, scope: Procedure, operators: Mapping[str, str], private: Collection[str], lines: Sequence[str],
             last_line: int) -> _Nest | str | None:
    """Describe ``nest`` when it only accumulates scalars the rewrite can handle; otherwise say why not."""
    assigned: dict[str, list[Base]] = {}
    counts: dict[str, int] = {}
    obstacle: str | None = None
    opening = line_span(nest)[0]
    for node in walk(nest):
        kind = kind_of(node)
        if kind == "Comment":
            # A comment before the DO statement belongs to the construct, but not to the loop.
            if re.match(r"\s*!\$", str(node)) and node.item is not None and node.item.span[0] > opening:
                obstacle = obstacle or "a directive inside the nest"
        elif kind.endswith("_Stmt") and kind not in _STATEMENTS:
            obstacle = obstacle or "a statement other than assignments, IF and DO: " + kind
        elif kind == "Nonlabel_Do_Stmt" and (node.items[1] is None or node.items[1].items[1] is None):
            obstacle = obstacle or "a loop that is not counted"
        elif kind == "Assignment_Stmt":
            if kind_of(node.items[0]) != "Name":
                obstacle = obstacle or "an assignment to an array element or a field"
            else:
                assigned.setdefault(str(node.items[0]).lower(), []).append(node)
    for name in names_in(nest):
        counts[name] = counts.get(name, 0) + 1

    scopes = (scope.node, *scope.hosts)

    def declared(name: str) -> tuple[tuple[str, str, bool] | None, int | None]:
        return next(((found, index) for index, found in enumerate(_declaration(name, item) for item in scopes)
                     if found is not None), (None, None))

    reductions: dict[str, str] = {}
    for name, statements in assigned.items():
        found = {_operator(statement, name) for statement in statements}
        operator = _OPERATORS.get(next(iter(found))) if len(found) == 1 and None not in found else None
        # Every mention of the variable is its own accumulation: the target, and itself once on the right.
        mentions = sum(1 + names_in(statement.items[2]).count(name) for statement in statements)
        if operator is not None and counts[name] == mentions:
            reductions[name] = operator
    if not reductions:
        return None
    if obstacle is not None:
        return obstacle
    described: dict[str, tuple[str, str, str]] = {}
    for name, operator in reductions.items():
        (declaration, _), stated = declared(name), operators.get(name)
        if declaration is None or declaration[2] or re.search(r"\b(parameter|pointer|allocatable)\b", declaration[1]):
            return f"no scalar declaration of {name} in the procedure, its host or its module"
        category = _category(declaration[0])
        if category is None or (category == "logical") != (operator in {".or.", ".and."}):
            return f"{name} has a type its accumulation is not rewritten for: {declaration[0]}"
        if stated is not None and _OPERATORS.get(stated) != operator:
            return f"{name} accumulates with {operator}, not with the stated {stated}"
        if operator == "+" and category == "real" and stated is None:
            return (f"the sum {name} depends on the order of its terms; "
                    f"a reduction(+: {name}) directive or OpenMP clause says the order is free")
        described[name] = (operator, category, declaration[0])

    loops, innermost = _prefix(nest, assigned)
    if not loops:
        return "loop bounds that the nest computes"
    if any(variable in assigned for variable, *_ in loops):
        return "an assignment to a loop variable"
    body = (line_span(required_part(innermost, "Nonlabel_Do_Stmt"))[1] + 1,
            line_span(required_part(innermost, "End_Do_Stmt"))[0] - 1)

    inner_variables = {str(statement.items[1].items[1][0]).lower() for statement in walk(innermost)
                       if kind_of(statement) == "Nonlabel_Do_Stmt"} - {loops[-1][0]}
    from .procedures import escaping_names

    escaping = escaping_names(scope.node)
    temporaries: dict[str, str] = {}
    after = "".join(strip_inline_comment(line.rstrip("\n"))[0] + "\n" for line in lines[line_span(nest)[1]:last_line])
    for name in sorted((set(assigned) | inner_variables) - set(described)):
        declaration, depth = declared(name)
        if declaration is None or declaration[2] or _category(declaration[0]) is None:
            return f"no scalar declaration of {name} in the procedure, its host or its module"
        if name not in private:
            # The rewritten nest computes it in a copy, so the variable itself must not be needed afterwards.
            if depth != 0 or "save" in declaration[1] or name in escaping:
                return f"{name} is not local to the procedure and no private clause names it"
            if re.search(rf"(?i)(?<![\w%]){re.escape(name)}(?!\w)", after):
                return f"{name} is named again after the nest and no private clause names it"
        temporaries[name] = declaration[0]

    return _Nest(loops, body, described, temporaries)


def _over_one_array(nest: Base) -> Base:
    """The nest inside ``nest`` that runs over one array, where the loops around it choose the array.

        do j = 1, 2
          do i = 1, 6
            do k = 1, size(faces(i, j)%points)
              total = total + faces(i, j)%points(k)%flux

    Each element of ``faces`` has a list of its own, and the loops over
    ``i`` and ``j`` go from list to list: they run around the nest over the
    elements of one list, which accumulates once for each. ``nest`` itself
    where its loops choose no array.
    """
    node = nest
    while True:
        control = required_part(node, "Nonlabel_Do_Stmt").items[1]
        inner = [item for item in node.content if kind_of(item) not in {"Comment", "Nonlabel_Do_Stmt", "End_Do_Stmt"}]
        if control is None or control.items[1] is None or len(inner) != 1 \
                or kind_of(inner[0]) != "Block_Nonlabel_Do_Construct":
            return node
        variable = str(control.items[1][0]).lower()
        # An element of an array component of the element that the loop's variable selects.
        if not any(len(reference.items) >= 3 and kind_of(reference.items[0]) == "Part_Ref"
                   and kind_of(reference.items[1]) == "Part_Ref" and variable in names_in(reference.items[0].items[1])
                   for reference in walk(inner[0]) if kind_of(reference) == "Data_Ref"):
            return node
        node = inner[0]


def _lowered(nest: Base, info: _Nest, number: int, lines: Sequence[str], listed: bool = False,
             kept: Mapping[str, str] | None = None) -> _Lowered:
    """Text that replaces the nest, and the declarations it needs.

    ``listed`` is for a nest that loops go around from array to array: its
    final values go behind those of the arrays before it (``base``), into an
    array that holds them for all the arrays. ``kept`` names, for the
    variables whose value stays on the device, the array of one element that
    holds it: a nest folds the final values into it, in the order the host
    would.
    """
    kept = kept or {}
    first, last = line_span(nest)
    original = lines[first - 1:last]
    indent = original[0][:len(original[0]) - len(original[0].lstrip())]
    tag = f"fort_red{number}_"
    count = len(info.loops)
    reductions = list(info.reductions.items())
    copies = {name: f"{tag}v_{name}" for name in (*info.temporaries, *(loop[0] for loop in info.loops))}
    accumulators = {name: f"{tag}a{index}" for index, (name, _) in enumerate(reductions, 1)}

    declarations = [
        switch(tag),
        f"logical :: {tag}on, {tag}now",
        f"integer(selected_int_kind(18)) :: {tag}wide",
        f"integer :: {tag}slot, {tag}t, {tag}o, {tag}total, {tag}used, {tag}last",
        *(f"integer :: {tag}l{axis}, {tag}s{axis}, {tag}n{axis}, {copies[loop[0]]}"
          for axis, loop in enumerate(info.loops, 1)),
        *(f"{dtype} :: {copies[name]}" for name, dtype in info.temporaries.items())]
    if listed:
        declarations += [f"integer :: {tag}list, {tag}lists, {tag}base",
                         f"integer(selected_int_kind(18)), allocatable, save :: {tag}wides(:)"]
    # Where a final value stands in its array.
    place = f"{tag}base + {tag}slot" if listed else f"{tag}slot"
    start: list[str] = []
    fold: list[str] = []
    merge: list[str] = []
    stay: list[str] = []
    store: list[tuple[str, list[str]]] = []
    initial: list[str] = []
    needs_infinity = False
    for index, (name, (operator, category, dtype)) in enumerate(reductions, 1):
        accumulator, partial, final, identity = accumulators[name], f"{tag}p{index}", f"{tag}q{index}", f"{tag}i{index}"
        stored = "integer" if category == "logical" else dtype
        # A scalar that lives only inside a compiled nest is a one-byte logical there.
        declarations.append(f"{'logical(1)' if category == 'logical' else dtype} :: {accumulator}")
        if listed:
            declarations += [f"{stored}, save, target :: {partial}({SLOTS})",
                             f"{stored}, allocatable, save :: {final}(:)"]
        else:
            declarations.append(f"{stored}, save, target :: {partial}({SLOTS}), {final}({FINAL})")
        if operator in {"max", "min"}:
            declarations.append(f"{dtype} :: {identity}")
            if category == "real":
                needs_infinity = True
                sign = "fort_red_negative_inf" if operator == "max" else "fort_red_positive_inf"
                initial.append(f"{identity} = fort_red_ieee_value({name}, {sign})")
            else:
                initial.append(f"{identity} = " + (f"-huge({name}) - 1" if operator == "max" else f"huge({name})"))
            start.append(f"{accumulator} = {identity}")
            fold.append(f"{accumulator} = {operator}({accumulator}, {partial}({tag}t))")
            if name in kept:
                stay.append(f"{kept[name]}({tag}one) = {operator}({kept[name]}({tag}one), {final}({place}))")
            else:
                merge.append(f"{name} = {operator}({name}, {final}({place}))")
        elif operator == "+":
            start.append(f"{accumulator} = 0")
            fold.append(f"{accumulator} = {accumulator} + {partial}({tag}t)")
            if name in kept:
                stay.append(f"{kept[name]}({tag}one) = {kept[name]}({tag}one) + {final}({place})")
            else:
                merge.append(f"{name} = {name} + {final}({place})")
        else:
            # A logical accumulates one way only: .or. can turn true, .and. can turn false.
            turned, rest = (".true.", ".false.") if operator == ".or." else (".false.", ".true.")
            test = "/= 0" if operator == ".or." else "== 0"
            start.append(f"{accumulator} = {rest}")
            fold.append(f"if ({partial}({tag}t) {test}) {accumulator} = {turned}")
            merge.append(f"if ({final}({place}) {test}) {name} = {turned}")
        for target, element in ((partial, f"{tag}slot"), (final, place)):
            if category == "logical":
                store.append((target, [f"if ({accumulator}) then", f"  {target}({element}) = 1", "else",
                                       f"  {target}({element}) = 0", "end if"]))
            else:
                store.append((target, [f"{target}({element}) = {accumulator}"]))

    def put(depth: int, items: Iterable[str]) -> list[str]:
        return [indent + "  " * depth + item + "\n" for item in items]

    def partial_results(depth: int, limit: str, stride: int, target: str) -> list[str]:
        """The nest that gives each of ``limit`` slots every ``stride``-th iteration and stores what it accumulates."""
        nest_text = put(depth, [f"do {tag}slot = 1, {limit}", *("  " + item for item in start),
                                f"  do {tag}t = {tag}slot, {tag}total, {stride}"])
        if count == 1:
            nest_text += put(depth + 2, [f"{copies[info.loops[0][0]]} = {tag}l1 + ({tag}t - 1) * {tag}s1"])
        else:
            nest_text += put(depth + 2, [f"{tag}o = {tag}t - 1"])
            for axis in range(count, 1, -1):
                nest_text += put(depth + 2, [
                    f"{copies[info.loops[axis - 1][0]]} = {tag}l{axis} + mod({tag}o, {tag}n{axis}) * {tag}s{axis}",
                    f"{tag}o = {tag}o / {tag}n{axis}"])
            nest_text += put(depth + 2, [f"{copies[info.loops[0][0]]} = {tag}l1 + {tag}o * {tag}s1"])
        nest_text += renamed_lines(lines[info.body[0] - 1:info.body[1]], {**copies, **accumulators})
        nest_text += put(depth + 1, ["end do"])
        for stored, items in store:
            if stored.startswith(f"{tag}{target}"):
                nest_text += put(depth + 1, items)
        return nest_text + put(depth, ["end do"])

    # The directive is all this text says about the domain, so the nests read as plain Fortran.
    setup = put(0, [f"{tag}wide = -1", f"{tag}now = .false.", f"!$fort active({tag}now)",
                    f"if ({tag}compiled) then", f"  if ({tag}now) then"])
    bounds = [item for axis, (_, lower, upper, step) in enumerate(info.loops, 1) for item in (
        f"{tag}l{axis} = {lower}", f"{tag}s{axis} = {step}",
        f"{tag}n{axis} = max(0, (({upper}) - {tag}l{axis} + {tag}s{axis}) / {tag}s{axis})")]
    setup += put(2, bounds)
    setup += put(2, [f"{tag}wide = " + " * ".join(
        [f"int({tag}n1, kind({tag}wide))", *(f"{tag}n{axis}" for axis in range(2, count + 1))])])
    setup += put(0, ["  end if", "end if",
                     # One default integer counts the iterations: a nest with more of them stays on the host.
                     f"{tag}on = {tag}wide > 0 .and. {tag}wide <= huge({tag}total)"])
    device = put(0, [f"if ({tag}on) then", f"  {tag}total = int({tag}wide)", f"  {tag}last = min({FINAL}, {tag}total)",
                     *("  " + item for item in initial), f"  if ({tag}total <= {DIRECT}) then"])
    # A short nest gives FINAL slots every FINAL-th iteration; the host folds what they store.
    device += partial_results(2, f"{tag}last", FINAL, "q")
    # A long one gives SLOTS slots every SLOTS-th iteration, and a second nest folds their results.
    device += put(1, ["else", f"  {tag}used = min({SLOTS}, {tag}total)"])
    device += partial_results(2, f"{tag}used", SLOTS, "p")
    device += put(2, [f"do {tag}slot = 1, {tag}last", *("  " + item for item in start),
                      f"  do {tag}t = {tag}slot, {tag}used, {FINAL}", *("    " + item for item in fold), "  end do"])
    for stored, items in store:
        if stored.startswith(f"{tag}q"):
            device += put(3, items)
    device += put(0, ["    end do", "  end if", "end if"])
    host = put(0, [f"if ({tag}on) then",
                   # What stays on the device is folded there, by one thread: the order is the host's.
                   *([f"  do {tag}one = 1, 1", f"    do {tag}slot = 1, {tag}last", *("      " + item for item in stay),
                      "    end do", "  end do"] if stay else []),
                   *([f"  do {tag}slot = 1, {tag}last", "    !$fort host", *("    " + item for item in merge),
                      "  end do"] if merge else []),
                   # A completed DO leaves its variable one step past the last iteration.
                   *(f"  {variable} = {tag}l{axis} + {tag}n{axis} * {tag}s{axis}"
                     for axis, (variable, *_) in enumerate(info.loops, 1)),
                   # With the values on the device and the nest not rewritten for them, the host needs them all back.
                   "else", f"  !$fort publish if({tag}wide /= 0)"])
    header = line_span(required_part(nest, "Nonlabel_Do_Stmt"))[1] - first + 1
    host += [*original[:header], indent + "  !$fort host\n", *original[header:]]
    host += put(0, ["end if"])
    if stay:
        declarations.append(f"integer :: {tag}one")
    return {"setup": setup, "device": device, "host": host, "bounds": bounds, "declarations": declarations,
            "infinity": needs_infinity, "on": f"{tag}on", "indent": indent,
            "finals": [f"{tag}q{index}" for index in range(1, len(reductions) + 1)],
            "folded": [f"{tag}q{index}" for index, (name, _) in enumerate(reductions, 1) if name not in kept],
            "nests": LOWERED_NESTS + bool(stay)}


class ElementSums(TypedDict):
    """A nest that sums into elements of arrays, and the arrays whose sums it now takes one outer iteration at a time."""

    procedure: str
    line: int
    arrays: list[str]


def _adds_to(statement: Base, name: str) -> bool:
    """``a(s) = a(s) + ...`` or ``a(s) = ... + a(s)``, with nothing else of the array ``a`` on the right."""
    element, value = _compact(statement.items[0]), statement.items[2]
    if kind_of(value) != "Level_2_Expr" or names_in(value).count(name) != 1:
        return False
    if value.items[1] == "+" and _compact(value.items[2]) == element:
        return True
    node = value
    while kind_of(node) == "Level_2_Expr" and len(node.items) == 3:
        node = node.items[0]
    return _compact(node) == element


def _element_sums(nest: Base, scope: Procedure, operators: Mapping[str, str], first_line: str
                  ) -> tuple[list[tuple[str, ...]], dict[str, tuple[str, str]]]:
    """The prefix loops of ``nest`` and, for each array it only sums into elements of, the element and its type text.

    The arrays are those the directive names with ``+`` whose every mention in
    the nest is one of ``a(s) = a(s) + ...``, with one ``s`` that names
    nothing the nest assigns and not the variable of the innermost prefix
    loop. No array when the nest holds what the rewrite does not take: fewer
    than two prefix loops, a directive, a statement other than assignments,
    IF and DO.
    """
    nothing: tuple[list[tuple[str, ...]], dict[str, tuple[str, str]]] = ([], {})
    candidates = {name for name, operator in operators.items() if operator == "+"}
    opening = line_span(nest)[0]
    targets: set[str] = set()
    sums: dict[str, list[Base]] = {}
    for node in walk(nest):
        kind = kind_of(node)
        if kind == "Comment":
            if re.match(r"\s*!\$", str(node)) and node.item is not None and node.item.span[0] > opening:
                return nothing
        elif (kind.endswith("_Stmt") and kind not in _STATEMENTS) or (
                kind == "Nonlabel_Do_Stmt" and (node.items[1] is None or node.items[1].items[1] is None)):
            return nothing
        elif kind == "Nonlabel_Do_Stmt":
            targets.add(str(node.items[1].items[1][0]).lower())
        elif kind == "Assignment_Stmt":
            target = node.items[0]
            name = str(target.items[0] if kind_of(target) == "Part_Ref" else target).lower()
            if kind_of(target) == "Part_Ref" and name in candidates:
                sums.setdefault(name, []).append(node)
            else:
                targets.add(names_in(target)[0] if kind_of(target) not in {"Name", "Part_Ref"} else name)
    loops, _ = _prefix(nest, targets)
    if len(loops) < 2 or not re.match(r"(?i)\s*do\b", first_line):
        return nothing
    free = {loop[0] for loop in loops[:-1]}
    counts: dict[str, int] = {}
    for name in names_in(nest):
        counts[name] = counts.get(name, 0) + 1
    found: dict[str, tuple[str, str]] = {}
    for name, statements in sums.items():
        elements = {_compact(statement.items[0]) for statement in statements}
        declaration = next((item for item in (_declaration(name, part) for part in (scope.node, *scope.hosts))
                            if item is not None), None)
        if len(elements) != 1 or declaration is None or not declaration[2] \
                or _category(declaration[0]) not in {"real", "integer"} or "pointer" in declaration[1]:
            continue
        element = statements[0].items[0]
        subscripts = set(names_in(element.items[1]))
        if subscripts & (targets - free) or name in subscripts:
            continue

        # Every mention of the array is its own sum: the element, and itself once on the right.
        if all(_adds_to(statement, name) for statement in statements) and counts[name] == 2 * len(statements):
            found[name] = (str(element), declaration[0])
    return loops, found


def _replaced_element(lines: Sequence[str], name: str, element: str, new: str) -> tuple[list[str], int]:
    """``lines`` with every ``name(...)`` that is ``element`` written as ``new``, and how many there were."""
    pattern = re.compile(rf"(?i)(?<![\w%]){re.escape(name)}\s*\(")
    count = 0
    result: list[str] = []
    for line in lines:
        code, comment = strip_inline_comment(line.rstrip("\n"))
        cursor, parts = 0, []
        for match in pattern.finditer(code):
            if match.start() < cursor:
                continue
            depth, end = 1, match.end()
            while end < len(code) and depth:
                depth += {"(": 1, ")": -1}.get(code[end], 0)
                end += 1
            if depth or _compact(code[match.start():end]) != _compact(element):
                continue
            parts += [code[cursor:match.start()], new]
            cursor = end
            count += 1
        result.append("".join(parts) + code[cursor:] + comment + "\n")
    return result, count


def lower_element_sums(text: str, procedures: Iterable[str]) -> tuple[str, list[ElementSums]]:
    """Let the nests of the selected procedures that sum into array elements sum one outer iteration at a time.

    A nest under ``!$fort reduction(+: a)`` that mentions the array ``a`` only
    as ``a(s) = a(s) + term``, where ``s`` is the same everywhere and names
    nothing the nest's innermost loop changes, becomes

        allocate the partial sums: one for each iteration of the loops but the innermost
        a nest that sets them to zero
        the nest, adding each term to the partial sum of its iteration
        a nest that adds each partial sum to a(s)

    so that only the innermost loop has to run its iterations one after
    another. The partial sums are an allocatable array that the procedure
    saves; it is allocated anew only when the loops leave its bounds. The
    directive stays before the nest for what else it names. ``procedures``
    are ``module::name`` values or globs, as in a selection. Returns the new
    text and a record per rewritten nest.
    """
    lines = text.splitlines(keepends=True)
    patterns = [pattern.lower() for pattern in procedures]
    if not holds_selected(text, patterns) or not any(REDUCTION_LINE.match(line) for line in lines):
        return text, []
    edits: list[tuple[int, int, list[str]]] = []
    records: list[ElementSums] = []
    number = 0
    for scope in procedures_of(parse_fortran(text)):
        execution = part_of(scope.node, "Execution_Part")
        if execution is None or not any(fnmatchcase(scope.qualified, pattern) for pattern in patterns):
            continue
        declarations: list[str] = []
        for nest in walk(execution):
            if kind_of(nest) != "Block_Nonlabel_Do_Construct":
                continue
            first, last = line_span(nest)
            stated = first - 2
            while stated >= 0 and not lines[stated].strip():
                stated -= 1
            marker = REDUCTION_LINE.match(lines[stated]) if stated >= 0 else None
            if marker is None or any(start <= first <= end for start, end, _ in edits):
                continue
            loops, found = _element_sums(nest, scope, parse_license(marker.group(0))[0], lines[first - 1])
            if not found:
                continue
            number += 1
            outer = loops[:-1]
            # The innermost of the outer loops runs along the first dimension.
            position = ", ".join(loop[0] for loop in reversed(outer))
            lower = [f"min({loop[1]}, {loop[2]})" for loop in reversed(outer)]
            upper = [f"max({loop[1]}, {loop[2]})" for loop in reversed(outer)]
            indent = lines[first - 1][:len(lines[first - 1]) - len(lines[first - 1].lstrip())]
            body = lines[first - 1:last]
            setup: list[str] = []
            zero: list[str] = []
            fold: list[str] = []
            complete = True
            for index, (name, (element, dtype)) in enumerate(sorted(found.items()), 1):
                partial = f"fort_sum{number}_p{index}"
                body, replaced = _replaced_element(body, name, element, f"{partial}({position})")
                complete &= replaced == 2 * sum(
                    1 for statement in walk(nest) if kind_of(statement) == "Assignment_Stmt"
                    and _compact(statement.items[0]) == _compact(element))
                declarations.append(f"{dtype}, allocatable, save :: {partial}({', '.join(':' * len(outer))})")
                setup += [f"if (allocated({partial})) then",
                          f"  if (any(lbound({partial}) > [{', '.join(lower)}]) .or. "
                          f"any(ubound({partial}) < [{', '.join(upper)}])) then",
                          f"    !$fort release({partial})",
                          f"    deallocate({partial})",
                          "  end if",
                          "end if",
                          f"if (.not. allocated({partial})) allocate({partial}("
                          + ", ".join(f"{low}:{high}" for low, high in zip(lower, upper, strict=True)) + "))"]
                zero.append(f"{partial}({position}) = 0")
                fold.append(f"{element} = {element} + {partial}({position})")
            if not complete:
                # An element written over several lines: the nest stays as it is.
                number -= 1
                del declarations[-len(found):]
                continue

            def around(statements: Sequence[str], outer: Sequence[tuple[str, ...]] = outer, indent: str = indent
                       ) -> list[str]:
                """The outer loops around ``statements``."""
                depth = len(outer)
                return [*(f"{indent}{'  ' * level}do {loop[0]} = {loop[1]}, {loop[2]}, {loop[3]}\n"
                          for level, loop in enumerate(outer)),
                        *(f"{indent}{'  ' * depth}{statement}\n" for statement in statements),
                        *(f"{indent}{'  ' * level}end do\n" for level in reversed(range(depth)))]

            edits.append((stated + 1, last, [*(indent + line + "\n" for line in setup), *around(zero),
                                             lines[stated], *body, *around(fold)]))
            records.append({"procedure": scope.qualified, "line": first, "arrays": sorted(found)})
        if declarations:
            after = declarations_end(scope.node)
            heading = line_span(heading_of(scope.node))[0]
            indent = " " * (len(lines[heading - 1]) - len(lines[heading - 1].lstrip()) + 2)
            edits.append((after + 1, after, [indent + item + "\n" for item in declarations]))
    for first, last, replacement in sorted(edits, key=lambda edit: (edit[0], edit[1]), reverse=True):
        lines[first - 1:last] = replacement
    return "".join(lines), records


class IterationSums(TypedDict):
    """A loop at ``line`` each of whose iterations sums into the scalars ``sums``, which the device now sums in parts."""

    procedure: str
    line: int
    sums: list[str]


def _iteration_sums(loop: Base, scope: Procedure, lines: Sequence[str]
                    ) -> tuple[tuple[str, ...], Base, dict[str, tuple[Base, str]], list[Base]] | None:
    """What makes a loop one whose iterations each sum a nest's terms into scalars; None for any other loop.

    Returns the loop's variable and bounds, the nest that sums, by scalar the
    statement that gives it its first value and its type, and the statements
    after the nest.
    """
    control = required_part(loop, "Nonlabel_Do_Stmt").items[1]
    if control is None or control.items[1] is None:
        return None
    variable, limits = control.items[1]
    header = (str(variable).lower(), *(str(limit) for limit in limits), *(["1"] if len(limits) == 2 else []))
    body = [item for item in loop.content if kind_of(item) not in {"Comment", "Nonlabel_Do_Stmt", "End_Do_Stmt"}]
    nests = [index for index, item in enumerate(body) if kind_of(item) == "Block_Nonlabel_Do_Construct"]
    if len(nests) != 1 or not nests[0] or collapsed_loops(strip_inline_comment(lines[line_span(loop)[0] - 1].rstrip("\n"))[1]) > 1:
        return None
    first, nest, after = body[:nests[0]], body[nests[0]], body[nests[0] + 1:]
    # The nest holds loops, conditions and sums, and assigns nothing else.
    sums: dict[str, list[Base]] = {}
    opening = line_span(nest)[0]
    for node in walk(nest):
        kind = kind_of(node)
        if kind == "Comment":
            if re.match(r"\s*!\$", str(node)) and node.item is not None and node.item.span[0] > opening:
                return None
        elif (kind.endswith("_Stmt") and kind not in _STATEMENTS) or (
                kind == "Nonlabel_Do_Stmt" and (node.items[1] is None or node.items[1].items[1] is None)):
            return None
        elif kind == "Assignment_Stmt":
            if kind_of(node.items[0]) != "Name":
                return None
            sums.setdefault(str(node.items[0]).lower(), []).append(node)
    counts: dict[str, int] = {}
    for name in names_in(nest):
        counts[name] = counts.get(name, 0) + 1
    assigned = {header[0], *sums, *(str(item.items[1].items[1][0]).lower() for item in walk(nest)
                                   if kind_of(item) == "Nonlabel_Do_Stmt")}
    found: dict[str, tuple[Base, str]] = {}
    for statement in first:
        # Before the nest stands the first value of each sum, which is the same for every term's order.
        name = str(statement.items[0]).lower() if kind_of(statement) == "Assignment_Stmt" \
            and kind_of(statement.items[0]) == "Name" else None
        declaration = next((item for item in (_declaration(name, part) for part in (scope.node, *scope.hosts))
                            if item is not None), None) if name is not None else None
        if name is None or name not in sums or name in found or declaration is None or declaration[2] \
                or _category(declaration[0]) not in {"real", "integer"} or declaration[1] \
                or set(names_in(statement.items[2])) & assigned:
            return None
        found[name] = (statement, declaration[0])
    if set(found) != set(sums) or not found or any(name in header[1:] for name in assigned) or any(
            set(names_in(limit)) & assigned for limit in limits):
        return None
    # The nest has a loop to spare: one that can run its iterations at once around the innermost.
    if len(_prefix(nest, set(sums))[0]) < 2:
        return None
    for name, statements in sums.items():
        if counts[name] != 2 * len(statements) or not all(_operator(statement, name) == "+" for statement in statements):
            return None
    return header, nest, found, after


def lower_iteration_sums(text: str, procedures: Iterable[str]) -> tuple[str, list[IterationSums]]:
    """Let the device sum in parts what each iteration of a loop sums into a scalar, in the selected procedures.

    A profile of a field is a sum over each of its planes::

        do k = 1, nz
          s = 0
          do j = 1, ny
            do i = 1, nx
              if (inside(i,j,k)) s = s + u(i,j,k)
            end do
          end do
          profile(k) = s
        end do

    The source adds the terms of a plane in the order of its loops, which
    one thread of the device would have to do for each plane. The loop
    becomes three, with the sums of all iterations in an array that the
    procedure saves::

        do k = 1, nz
          sums(k) = 0
        end do
        !$fort reduction(+: sums)
        do k = 1, nz
          do j = 1, ny
            do i = 1, nx
              if (inside(i,j,k)) sums(k) = sums(k) + u(i,j,k)
            end do
          end do
        end do
        do k = 1, nz
          s = sums(k)
          profile(k) = s
        end do

    and the second is then summed like any nest that sums into the elements
    of an array (see ``lower_element_sums``): the terms of each innermost
    loop first, then those sums. That is not the order of the source: the
    last bits of a sum can differ from those of the host's, as they do
    between two orders of any sum. It is done for a loop that holds, in this
    order, the first values of the sums, one nest of at least two loops that
    only adds to them (under conditions or not), and whatever uses them.
    Returns the new text and a record per loop.
    """
    lines = text.splitlines(keepends=True)
    patterns = [pattern.lower() for pattern in procedures]
    if not holds_selected(text, patterns):
        return text, []
    edits: list[tuple[int, int, list[str]]] = []
    records: list[IterationSums] = []
    number = 0
    for scope in procedures_of(parse_fortran(text)):
        execution = part_of(scope.node, "Execution_Part")
        if execution is None or not any(fnmatchcase(scope.qualified, pattern) for pattern in patterns):
            continue
        declarations: list[str] = []
        for loop in walk(execution):
            if kind_of(loop) != "Block_Nonlabel_Do_Construct":
                continue
            first, last = line_span(loop)
            stated = first - 2
            while stated >= 0 and not lines[stated].strip():
                stated -= 1
            if any(start <= first <= end for start, end, _ in edits) or (stated >= 0 and REDUCTION_LINE.match(lines[stated])) \
                    or not re.match(r"(?i)\s*do\b", lines[first - 1]) or not re.match(r"(?i)\s*end\s*do\b", lines[last - 1]):
                continue
            found = _iteration_sums(loop, scope, lines)
            if found is None:
                continue
            (variable, lower, upper, _step), nest, sums, after = found
            indent = lines[first - 1][:len(lines[first - 1]) - len(lines[first - 1].lstrip())]
            names = {name: f"fort_acc{number + index}" for index, name in enumerate(sorted(sums), 1)}
            number += len(names)
            start, end = line_span(nest)
            body: list[str] = []
            for line in lines[start - 1:end]:
                code, comment = strip_inline_comment(line.rstrip("\n"))
                for name, array in names.items():
                    code = re.sub(rf"(?i)(?<![\w%]){re.escape(name)}(?!\w)", f"{array}({variable})", code)
                body.append(code + comment + "\n")
            setup: list[str] = []
            for name, array in names.items():
                declarations.append(f"{sums[name][1]}, allocatable, save :: {array}(:)")
                setup += [f"if (allocated({array})) then",
                          f"  if (lbound({array}, 1) > min({lower}, {upper}) .or. ubound({array}, 1) < max({lower}, {upper})) then",
                          f"    !$fort release({array})",
                          f"    deallocate({array})",
                          "  end if",
                          "end if",
                          f"if (.not. allocated({array})) allocate({array}(min({lower}, {upper}):max({lower}, {upper})))"]
            given = [f"{indent}  {array}({variable}) = {sums[name][0].items[2]}\n" for name, array in names.items()]
            taken = [f"{indent}  {name} = {array}({variable})\n" for name, array in names.items()]
            rest = lines[line_span(after[0])[0] - 1:line_span(after[-1])[1]] if after else []
            edits.append((first, last, [
                *(indent + line + "\n" for line in setup),
                lines[first - 1], *given, lines[last - 1],
                f"{indent}!$fort reduction(+: {', '.join(names.values())})\n",
                lines[first - 1], *body, lines[last - 1],
                lines[first - 1], *taken, *rest, lines[last - 1]]))
            records.append({"procedure": scope.qualified, "line": first, "sums": sorted(sums)})
        if declarations:
            place = declarations_end(scope.node)
            heading = line_span(heading_of(scope.node))[0]
            margin = " " * (len(lines[heading - 1]) - len(lines[heading - 1].lstrip()) + 2)
            edits.append((place + 1, place, [margin + item + "\n" for item in declarations]))
    for first, last, replacement in sorted(edits, key=lambda edit: (edit[0], edit[1]), reverse=True):
        lines[first - 1:last] = replacement
    return "".join(lines), records


_PLAIN_INTRINSICS = {"abs", "max", "min", "real", "int", "dble", "nint", "sqrt", "sign", "mod", "modulo", "kind"}
_CONSTRUCTS = {"Block_Nonlabel_Do_Construct"}


def _plain(expression: Base | None) -> bool:
    """Whether an expression names only scalars: no element, no section and no call but of a numeric intrinsic."""
    for node in walk(expression):
        kind = kind_of(node)
        if kind in {"Part_Ref", "Function_Reference", "Array_Constructor", "Structure_Constructor", "Array_Section",
                    "Section_Subscript_List", "Procedure_Designator"}:
            return False
        if kind == "Intrinsic_Function_Reference" and str(node.items[0]).lower() not in _PLAIN_INTRINSICS:
            return False
    return True


def _inside(node: Base, kinds: Collection[str], top: Base) -> bool:
    """Whether ``node`` stands in a construct of one of ``kinds`` below ``top``."""
    above = node.parent
    while above is not None and above is not top:
        if kind_of(above) in kinds:
            return True
        above = above.parent
    return False


def _named(name: str, text: str) -> bool:
    """Whether ``text`` names the variable ``name`` (not a field of that name)."""
    return re.search(rf"(?<![\w%]){re.escape(name)}(?!\w)", text) is not None


def _kept_values(scope: Procedure, lines: Sequence[str], nests: Sequence[tuple[Base, _Nest]], taken: int
                 ) -> dict[str, tuple[str, str]]:
    """The variables of a procedure whose accumulated value stays on the device: name -> (array of one element, type).

    Such a variable is the procedure's own and plain: a scalar it declares
    on one line with no attribute and no first value, that is no dummy, no
    function result and no loop variable, and that no directive and no
    internal procedure names. Kept as the one element of an array, it is to
    host statements what any array is: they ask for it where they name it.
    So the rewrite is right whatever uses the variable; it is made where a
    nest reads it, which is where it saves the way to the host and back.
    """
    from .procedures import escaping_names

    execution = required_part(scope.node, "Execution_Part")
    internal = part_of(scope.node, "Internal_Subprogram_Part")
    inner_names = set(names_in(internal)) if internal is not None else set()
    loop_variables = {str(node.items[1].items[1][0]).lower() for node in walk(scope.node)
                      if kind_of(node) == "Nonlabel_Do_Stmt" and node.items[1] is not None
                      and node.items[1].items[1] is not None}
    first, last = line_span(scope.node)
    directives = " ".join(strip_inline_comment(line.rstrip("\n"))[1].lower() for line in lines[first - 1:last]
                          if "!$" in line and not REDUCTION_LINE.match(line))
    specification = part_of(scope.node, "Specification_Part")
    accumulated = {name: dtype for _nest, info in nests
                   for name, (_operator, category, dtype) in info.reductions.items() if category != "logical"}
    own = {id(nest) for nest, _info in nests}
    cells: dict[str, tuple[str, str]] = {}
    for name, dtype in sorted(accumulated.items()):
        declared = [(node, entity) for node in (specification.content if specification is not None else ())
                    if kind_of(node) == "Type_Declaration_Stmt" for entity in node.items[2].items
                    if str(entity.items[0]).lower() == name]
        if len(declared) != 1 or name in escaping_names(scope.node) or name in loop_variables or name in inner_names \
                or _named(name, directives):
            continue
        node, entity = declared[0]
        span = line_span(node)
        if node.items[1] is not None or any(item is not None for item in entity.items[1:]) or span[0] != span[1] \
                or lines[span[0] - 1].rstrip().endswith("&"):
            continue
        # Its declaration is all the specifications say of it (no SAVE, COMMON, NAMELIST or EQUIVALENCE names it).
        if specification is not None and sum(
                _named(name, strip_inline_comment(line.rstrip("\n"))[0].lower())
                for line in lines[line_span(specification)[0] - 1:line_span(specification)[1]]) != 1:
            continue
        # A nest that reads the value without accumulating it: what the device runs with it.
        reads = any(kind_of(loop) == "Block_Nonlabel_Do_Construct" and id(loop) not in own
                    and not _inside(loop, _CONSTRUCTS, execution) and name in names_in(loop)
                    and not any(kind_of(item) == "Assignment_Stmt" and kind_of(item.items[0]) == "Name"
                                and str(item.items[0]).lower() == name for item in walk(loop))
                    for loop in walk(execution))
        if reads:
            cells[name] = (f"fort_kept{taken + len(cells) + 1}", dtype)
    return cells


def _decided_nests(construct: Base, cells: Collection[str], execution: Base, lines: Sequence[str], end: int
                   ) -> tuple[str, list[Base], tuple[int, int]] | None:
    """The condition, the nests and the lines of an IF construct that a kept value decides and whose nests can ask it.

    The construct has one branch, a condition of kept values and constants
    on one line, and nothing but loop nests in it. Its loops then run
    whatever the value is: their bounds must be safe to ask for, nothing in
    them may change the value, and nothing after the construct may ask
    where a loop variable was left.
    """
    if kind_of(construct) != "If_Construct" or _inside(construct, _CONSTRUCTS, execution):
        return None
    # Comments before the IF statement belong to the construct.
    opening = required_part(construct, "If_Then_Stmt")
    body = [item for item in construct.content[construct.content.index(opening) + 1:-1] if kind_of(item) != "Comment"]
    named = set(names_in(opening.items[0]))
    if not named or not named <= set(cells) or not _plain(opening.items[0]) or not body \
            or any(kind_of(item) != "Block_Nonlabel_Do_Construct" for item in body):
        return None
    statements = [item for nest in body for item in walk(nest)]
    controls = [item.items[1] for item in statements if kind_of(item) == "Nonlabel_Do_Stmt"]
    if any(control is None or control.items[1] is None or not all(_plain(limit) for limit in control.items[1][1])
           for control in controls) \
            or any(kind_of(item) in {"Call_Stmt", "Function_Reference"}
                   or (kind_of(item) == "Assignment_Stmt" and set(names_in(item.items[0])) & named)
                   for item in statements):
        return None
    span = (line_span(opening)[0], line_span(construct.content[-1])[1])
    after = " ".join(strip_inline_comment(line.rstrip("\n"))[0].lower() for line in lines[span[1]:end])
    if any(_named(str(control.items[1][0]).lower(), after) for control in controls):
        return None
    match = re.match(r"(?i)\s*if\s*\((.*)\)\s*then\s*$", strip_inline_comment(lines[span[0] - 1].rstrip("\n"))[0])
    if match is None or line_span(opening)[0] != line_span(opening)[1]:
        return None
    return match.group(1).strip(), body, span


def _keep_on_device(text: str, kept: Mapping[str, Mapping[str, tuple[str, str]]]) -> str:
    """Write the variables ``kept`` names as the elements that hold them, and keep the host from asking for them.

    Every mention becomes ``array(1)``. Three kinds of statement would have
    the host ask for the value where only the device needs it, and are
    written for the device:

    * the nest that folds the final values of a rewritten nest (written by
      the rewrite itself);
    * an assignment to the variable from scalars, which becomes a loop of one
      iteration: ``mean = mean / count``;
    * an IF construct of one branch that the variable decides and that holds
      nothing but loop nests: the condition goes into each nest.

    Any other statement that names the variable is host code that names an
    array, and gets its value where it stands.
    """
    lines = text.splitlines(keepends=True)
    edits: list[tuple[int, int, list[str]]] = []
    for scope in procedures_of(parse_fortran(text)):
        cells = kept.get(scope.qualified)
        execution = part_of(scope.node, "Execution_Part")
        if not cells or execution is None:
            continue
        first, last = line_span(execution)
        # The lines keep their numbers: what follows reads the tree of the text before.
        lines[first - 1:last] = renamed_lines(lines[first - 1:last],
                                              {name: f"{cell}(1)" for name, (cell, _) in cells.items()})
        heading = line_span(heading_of(scope.node))[0]
        margin = " " * (len(lines[heading - 1]) - len(lines[heading - 1].lstrip()) + 2)
        for node in required_part(scope.node, "Specification_Part").content:
            if kind_of(node) != "Type_Declaration_Stmt":
                continue
            rest = [entity for entity in node.items[2].items if str(entity.items[0]).lower() not in cells]
            mine = [cells[str(entity.items[0]).lower()] for entity in node.items[2].items
                    if str(entity.items[0]).lower() in cells]
            if mine:
                edits.append((*line_span(node), [
                    *([f"{margin}{node.items[0]} :: {', '.join(str(entity) for entity in rest)}\n"] if rest else []),
                    *(f"{margin}{dtype}, save, target :: {cell}(1)\n{margin}integer :: {cell}_one\n"
                      for cell, dtype in mine)]))

        def indent_of(line: int) -> str:
            return lines[line - 1][:len(lines[line - 1]) - len(lines[line - 1].lstrip())]

        decided: list[tuple[int, int]] = []
        for construct in walk(execution):
            found = _decided_nests(construct, cells, execution, lines, line_span(scope.node)[1])
            if found is None:
                continue
            condition, body, span = found
            replacement: list[str] = []
            cursor = span[0] + 1
            for nest in body:
                innermost = nest
                while True:
                    inner = [item for item in innermost.content
                             if kind_of(item) not in {"Comment", "Nonlabel_Do_Stmt", "End_Do_Stmt"}]
                    if len(inner) != 1 or kind_of(inner[0]) != "Block_Nonlabel_Do_Construct":
                        break
                    innermost = inner[0]
                opened = line_span(required_part(innermost, "Nonlabel_Do_Stmt"))[1]
                closed = line_span(required_part(innermost, "End_Do_Stmt"))[0]
                deep = indent_of(opened) + "  "
                replacement += [*lines[cursor - 1:opened], f"{deep}if ({condition}) then\n",
                                *lines[opened:closed - 1], f"{deep}end if\n", *lines[closed - 1:line_span(nest)[1]]]
                cursor = line_span(nest)[1] + 1
            replacement += lines[cursor - 1:span[1] - 1]
            edits.append((span[0], span[1], replacement))
            decided.append(span)
        for statement in walk(execution):
            if kind_of(statement) != "Assignment_Stmt" or kind_of(statement.items[0]) != "Name" \
                    or str(statement.items[0]).lower() not in cells or not _plain(statement.items[2]) \
                    or kind_of(statement.parent) == "If_Stmt" or _inside(statement, _CONSTRUCTS, execution):
                continue
            span = line_span(statement)
            if span[0] != span[1] or any(low <= span[0] <= high for low, high in decided):
                continue
            cell = cells[str(statement.items[0]).lower()][0]
            indent = indent_of(span[0])
            edits.append((span[0], span[1], [
                f"{indent}do {cell}_one = 1, 1\n",
                "  " + lines[span[0] - 1].replace(f"{cell}(1)", f"{cell}({cell}_one)"),
                f"{indent}end do\n"]))
    for first, last, replacement in sorted(edits, key=lambda edit: (edit[0], edit[1]), reverse=True):
        lines[first - 1:last] = replacement
    return "".join(lines)


def lower_reductions(text: str, procedures: Iterable[str]) -> tuple[str, list[ReductionRecord]]:
    """Rewrite the accumulating loop nests of the selected procedures in one source.

    ``procedures`` are ``module::name`` values or globs, as in a selection.
    The new text reaches the residency domain through directives only.
    Returns it and one record per nest that only accumulates scalars: its ``procedure``
    and ``line``, and either ``reason``, why it stays as it is, or ``tag``,
    the prefix of the names the rewrite introduced, with ``variables``.
    ``!$fort reduction`` lines are consumed either way.
    """
    lines = text.splitlines(keepends=True)
    patterns = [pattern.lower() for pattern in procedures]
    if not holds_selected(text, patterns):
        return text, []
    tree = parse_fortran(text)
    edits: list[tuple[int, int, list[str]]] = []
    records: list[ReductionRecord] = []
    kept_values: dict[str, dict[str, tuple[str, str]]] = {}
    number = 0
    for scope in procedures_of(tree):
        if not any(fnmatchcase(scope.qualified, pattern) for pattern in patterns):
            continue
        execution = part_of(scope.node, "Execution_Part")
        if execution is None:
            continue
        statement = heading_of(scope.node)
        last_line = line_span(scope.node.content[-1])[1]
        declarations: list[str] = []
        uses_infinity, lowered = False, False

        def runs(node: Base, inside: bool = False) -> Iterator[tuple[list[Base], bool]]:
            """Loop nests that directly follow each other, in every statement sequence of the procedure.

            Each run comes with whether it stands in the body of a loop. A loop
            whose body holds a nest beside other statements may run around
            nests (an iteration, a time loop) or be a nest itself, with an
            accumulation of its own in every iteration; the source says which
            by stating the order of the accumulation there.
            """
            run: list[Base] = []
            for item in getattr(node, "content", ()):
                kind = kind_of(item)
                if kind == "Block_Nonlabel_Do_Construct":
                    run.append(item)
                    continue
                if kind == "Comment":
                    continue
                if run:
                    yield run, inside
                    run = []
                if kind in {"If_Construct", "Block_Construct", "Associate_Construct"}:
                    yield from runs(item, inside)
            if run:
                yield run, inside
            for item in getattr(node, "content", ()):
                if kind_of(item) == "Block_Nonlabel_Do_Construct":
                    body = [part for part in item.content
                            if kind_of(part) not in {"Nonlabel_Do_Stmt", "End_Do_Stmt", "Comment"}]
                    if len(body) > 1 and any(kind_of(part) == "Block_Nonlabel_Do_Construct" for part in body):
                        yield from runs(item, True)

        def emit(group: Sequence[tuple[Base, _Nest, _Lowered]]) -> None:
            """One replacement for nests whose results can come back together."""
            first, last = line_span(group[0][0])[0], line_span(group[-1][0])[1]
            parts = [item[2] for item in group]
            indent = parts[0]["indent"]
            replacement = [line for part in parts for line in part["setup"]]
            replacement += [line for part in parts for line in part["device"]]
            condition = " .or. ".join(part["on"] for part in parts)
            # What stays on the device is not asked for.
            if any(part["folded"] for part in parts):
                replacement.append(
                    f"{indent}!$fort observe({', '.join(name for part in parts for name in part['folded'])})"
                    f" if({condition})\n")
            previous = first
            for (nest, _, part) in group:
                # Comments between the nests stay with the nest they precede.
                between = lines[previous - 1:line_span(nest)[0] - 1]
                replacement += [line for line in between if line.strip() and not REDUCTION_LINE.match(line)]
                replacement += part["host"]
                previous = line_span(nest)[1] + 1
            edits.append((first, last, replacement))

        def around(outer: Base, nest: Base, info: _Nest) -> tuple[list[str], list[str]] | None:
            """The DO and END DO lines of the loops that go from array to array around ``nest``, if they can be repeated.

            They are written three times: to count the arrays, to run the
            nest for each, and to take each array's values on the host.
            """
            (first, last), (inner_first, inner_last) = line_span(outer), line_span(nest)
            head = [strip_inline_comment(line.rstrip("\n"))[0].rstrip() + "\n" for line in lines[first - 1:inner_first - 1]]
            tail = [strip_inline_comment(line.rstrip("\n"))[0].rstrip() + "\n" for line in lines[inner_last:last]]
            head, tail = [line for line in head if line.strip()], [line for line in tail if line.strip()]
            if not head or len(head) != len(tail) or any(line.rstrip().endswith("&") for line in head) \
                    or not all(re.match(r"(?i)\s*do\s+\w+\s*=", line) for line in head) \
                    or not all(re.match(r"(?i)\s*end\s*do\s*$", line) for line in tail):
                return None
            # What the nest assigns must not decide which arrays the loops go to.
            assigned = {*info.reductions, *info.temporaries}
            if any(assigned & set(re.findall(r"\w+", line.lower())) for line in head):
                return None
            return head, tail

        def emit_listed(outer: Base, part: _Lowered, tag: str, head: Sequence[str], tail: Sequence[str]) -> None:
            """The replacement of loops around a nest: every array's nests first, then one trip for all their values."""
            first, last = line_span(outer)
            indent = part["indent"]
            margin = lines[first - 1][:len(lines[first - 1]) - len(lines[first - 1].lstrip())]

            def put(items: Iterable[str], nested: bool = True) -> list[str]:
                return [(indent if nested else margin) + item + "\n" for item in items]

            def loops(body: Sequence[str], first: Sequence[str] = ()) -> list[str]:
                return [*head, *put([*first, f"{tag}list = {tag}list + 1"]), *body, *tail]

            # Counting the arrays is the host's: no nest to try.
            replacement = put([f"{tag}lists = 0", f"{tag}list = 0"], False) \
                + loops(put([f"{tag}lists = {tag}list"]), ["!$fort host"])
            for final in part["finals"]:
                replacement += put([f"if (allocated({final})) then",
                                    f"  if (size({final}) < {FINAL} * {tag}lists) then",
                                    f"    !$fort release({final})",
                                    f"    deallocate({final})",
                                    "  end if",
                                    "end if",
                                    f"if (.not. allocated({final})) allocate({final}(max(1, {FINAL} * {tag}lists)))"],
                                   False)
            replacement += put([f"if (allocated({tag}wides)) then",
                                f"  if (size({tag}wides) < {tag}lists) deallocate({tag}wides)",
                                "end if",
                                f"if (.not. allocated({tag}wides)) allocate({tag}wides(max(1, {tag}lists)))",
                                f"{tag}list = 0", f"{tag}base = 0"], False)
            # The values of one array stand behind those of the arrays before it, so that what the device wrote
            # of the array of final values is one piece.
            advance = put([f"if ({tag}on) {tag}base = {tag}base + {tag}last"])
            replacement += loops([*part["setup"], *put([f"{tag}wides({tag}list) = {tag}wide"]), *part["device"], *advance])
            replacement += put([*([f"!$fort observe({', '.join(part['folded'])}) if({tag}base > 0)"]
                                  if part["folded"] else []),
                                f"{tag}list = 0", f"{tag}base = 0"], False)
            replacement += loops([*put([f"{tag}wide = {tag}wides({tag}list)",
                                        f"{tag}on = {tag}wide > 0 .and. {tag}wide <= huge({tag}total)",
                                        f"if ({tag}on) then", *("  " + item for item in part["bounds"]),
                                        f"  {tag}total = int({tag}wide)", f"  {tag}last = min({FINAL}, {tag}total)",
                                        "end if"]),
                                  *part["host"], *advance])
            edits.append((first, last, replacement))

        def analysed(outer: Base, inside: bool, scope: Procedure = scope, last_line: int = last_line
                     ) -> tuple[Base, _Nest | str | None]:
            """The nest of ``outer`` that accumulates, and what it accumulates or why it stays as it is."""
            first = line_span(outer)[0]
            stated = first - 2
            while stated >= 0 and not lines[stated].strip():
                stated -= 1
            marker = REDUCTION_LINE.match(lines[stated]) if stated >= 0 else None
            operators: Mapping[str, str]
            private: Collection[str]
            operators, private = parse_license(marker.group(0)) if marker else ({}, set())
            # What is said of the loops that choose an array is said of the nest over each array.
            nest = _over_one_array(outer)
            first, last = line_span(nest)
            if (re.match(r"(?i)\s*do\b", lines[first - 1]) and re.match(r"(?i)\s*end\s*do\b", lines[last - 1])
                    and (marker is not None or not inside)):
                return nest, _analyse(nest, scope, operators, private, lines, last_line)
            return nest, None

        # A value that only nests use after the nest that accumulates it stays on the device.
        accumulating = [analysed(outer, inside) for run, inside in runs(execution) for outer in run]
        cells = _kept_values(scope, lines, [(nest, info) for nest, info in accumulating if isinstance(info, _Nest)],
                             sum(len(item) for item in kept_values.values()))
        if cells:
            kept_values[scope.qualified] = cells

        for run, inside in runs(execution):
            group: list[tuple[Base, _Nest, _Lowered]] = []
            accumulated: set[str] = set()
            for outer in run:
                nest, info = analysed(outer, inside)
                first, last = line_span(nest)
                record: _ReductionPlace = {"procedure": scope.qualified, "line": first}
                if isinstance(info, str):
                    records.append({**record, "reason": info})
                if info is None or isinstance(info, str):
                    if group:
                        emit(group)
                    group, accumulated = [], set()
                    continue
                # Nests share one trip to the host unless a later one reads what an earlier one accumulates, or
                # one of them stands in loops of its own.
                if group and (set(names_in(nest)) & accumulated - set(info.reductions)
                              or not all(item[0] in run for item in (*group, (nest,)))):
                    emit(group)
                    group, accumulated = [], set()
                number += 1
                repeated = around(outer, nest, info) if nest is not outer else None
                staying = {name: cells[name][0] for name in info.reductions if name in cells}
                part = _lowered(nest, info, number, lines, listed=repeated is not None, kept=staying)
                declarations += part["declarations"]
                uses_infinity |= part["infinity"]
                lowered = True
                rewritten: RewrittenReduction = {**record, "tag": f"fort_red{number}_",
                                                 "variables": sorted(info.reductions)}
                if staying:
                    rewritten["kept"], rewritten["nests"] = sorted(staying), part["nests"]
                records.append(rewritten)
                if repeated is not None:
                    # The loops around the nest are rewritten with it: the nest of each array runs before any
                    # value is asked for.
                    if group:
                        emit(group)
                    group, accumulated = [], set()
                    emit_listed(outer, part, f"fort_red{number}_", *repeated)
                    rewritten["listed"] = True
                    continue
                group.append((nest, info, part))
                accumulated |= set(info.reductions)
            if group:
                emit(group)
        if lowered:
            indent = " " * (len(lines[line_span(statement)[0] - 1]) - len(lines[line_span(statement)[0] - 1].lstrip()) + 2)
            uses: list[str] = []
            if uses_infinity:
                uses += ["use, intrinsic :: ieee_arithmetic, only: fort_red_ieee_value => ieee_value, &",
                         "  fort_red_negative_inf => ieee_negative_inf, fort_red_positive_inf => ieee_positive_inf"]
            heading = line_span(statement)[1]
            declared_after = declarations_end(scope.node)
            if declared_after == heading:
                uses, declarations = uses + declarations, []
            if uses:
                edits.append((heading + 1, heading, [indent + item + "\n" for item in uses]))
            if declarations:
                edits.append((declared_after + 1, declared_after, [indent + item + "\n" for item in declarations]))
    # A stated order is used or not; either way the line has done its work.
    replaced = [(first, last) for first, last, _ in edits if last >= first]
    for index, line in enumerate(lines):
        if REDUCTION_LINE.match(line) and not any(first <= index + 1 <= last for first, last in replaced):
            edits.append((index + 1, index + 1, ["\n"]))
    for first, last, replacement in sorted(edits, key=lambda edit: (edit[0], edit[1]), reverse=True):
        if any(first <= other_first <= last and (other_first, other_last) != (first, last)
               for other_first, other_last, _ in edits if other_last >= other_first):
            # A marker line inside a replaced nest cannot occur: nests with directives are not rewritten.
            raise ValueError("Overlapping reduction rewrites")
        lines[first - 1:last] = replacement
    text = "".join(lines)
    return (_keep_on_device(text, kept_values) if kept_values else text), records
