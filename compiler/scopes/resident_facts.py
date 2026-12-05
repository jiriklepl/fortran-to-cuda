"""What one export works out once about the sources and then asks for again and again."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, TypedDict

from fparser.two.utils import Base

from compiler.frontend.source_effects import SourceEffects


class BoundProcedures(TypedDict):
    """The specific and generic bindings of the derived types by type and name, and each type's parents."""

    specific: dict[tuple[str, str], set[tuple[str, bool]] | None]
    generic: dict[tuple[str, str], set[str]]
    parents: dict[str, set[str]]


class LoopAnswer(NamedTuple):
    """A loop and the answer to a question about it."""

    loop: Base
    answer: bool


class CallSite(NamedTuple):
    """A CALL statement or a reference that may be one of a function, and the procedures it may reach."""

    node: Base
    names: list[str]


@dataclass
class ExportFacts:
    """The analysis of the sources of one export, with the answers that are kept once they are worked out.

    Each answer is filled in by the function that works it out. A node is
    kept beside an answer about it: an identity is only the node's own while
    the node lives.
    """

    analysis: SourceEffects
    # What the derived types bind (``calls.bound_procedures``), and the last names of all procedures.
    bound_procedures: BoundProcedures | None = None
    procedure_names: set[str] | None = None
    # By procedure and dummy procedure: the procedures that calls give it (``calls.given_procedures``).
    given_procedures: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)
    # By a question about a loop and the loop's identity: the answer (see ``loops``).
    loops: dict[tuple[str, int], LoopAnswer] = field(default_factory=dict)
    # By outermost procedure: the arrays of which it hands parts on (``parts.handed_parts``).
    handed_parts: dict[str, set[str]] = field(default_factory=dict)
    # By the identity of a CALL statement or a reference: what it may reach (``calls.callees``), and by
    # procedure all of them in the order of its statements (``calls.call_sites``).
    callees: dict[int, CallSite] = field(default_factory=dict)
    call_sites: dict[str, list[CallSite]] = field(default_factory=dict)
