"""
A sum that only nests use after the nest that takes it: the sources of its
tests.
"""

from compiler.tests.source_paths import RESIDENT

# The mean of a field is taken, divided, shifted by a number of the host's, and
# subtracted from the field where it is not zero.
# Nothing of this needs the mean on the host; storing it as the reference does.
KEPT_SOURCE = RESIDENT / "kept_values/kept.f90"
KEPT = KEPT_SOURCE.read_text()

MAIN = RESIDENT / "kept_values/keeping.f90"
