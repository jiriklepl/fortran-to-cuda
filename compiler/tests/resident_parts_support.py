"""
Tracers kept in one array, each handed to routines as an array of its own: the
sources of its tests.
"""

from compiler.tests.source_paths import RESIDENT

# A step hands each tracer and its change to routines that take them as arrays
# of two dimensions, and an internal routine names elements of the same parts
# in the arrays of all tracers: once in a nest over the grid, once at the points
# of a list.
# What a step records goes from tracer to tracer as well: the total of each, by
# a function that is handed the tracer, and the sums of all, in one assignment
# of the whole arrays.
# The mean is taken over all tracers by a routine that hands nothing on, of
# the arrays as a whole.
TRACERS_SOURCE = RESIDENT / "parts/tracers.f90"
TRACERS = TRACERS_SOURCE.read_text()

PROCEDURES = (
    "tracers::advance",
    "tracers::advance::sources",
    "tracers::tendency",
    "tracers::add",
    "tracers::record",
    "tracers::volume",
    "tracers::average",
)

MAIN = RESIDENT / "parts/tracing.f90"
