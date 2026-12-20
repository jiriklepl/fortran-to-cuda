"""
Arrays that one object of derived type holds as allocatable components: the
sources of their tests.
"""

from compiler.tests.source_paths import RESIDENT

# The sums of a field over its planes go into the arrays of one object.
# A running mean takes them through a routine bound to its type, which is
# handed the object; a function is handed the object too and cannot be looked
# into; and a list of runs holds objects of the same type.
PROFILING_SOURCE = RESIDENT / "components/profiling.f90"
PROFILING = PROFILING_SOURCE.read_text()

PROCEDURES = ("profiling::step", "profiling::planes")

MAIN = RESIDENT / "components/profiled.f90"
