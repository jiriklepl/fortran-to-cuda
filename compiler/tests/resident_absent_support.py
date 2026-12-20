"""
Arrays that a configuration does not carry, named by nests that run without
them: the sources of their tests.
"""

from compiler.tests.source_paths import RESIDENT

# A step warms its field only where the program was told to.
# The warming reads a dummy array, a module array that is allocated without an
# element when it is not wanted, and one that is then not allocated at all.
# The second nest names the dummy for its extent, and the third reads it
# wherever it runs.
HEAT = RESIDENT / "absent/heat.f90"

PROCEDURES = ("heat::step", "heat::spread", "heat::add")

# Told ``warm``, the program has all three arrays; otherwise two without an
# element and one not at all.
# It runs the step alone.
MAIN = RESIDENT / "absent/heating.f90"
