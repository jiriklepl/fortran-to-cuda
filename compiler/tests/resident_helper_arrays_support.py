"""
Routines of a nest that are handed arrays declared with their own lower
bounds: the sources of their tests.
"""

from compiler.tests.source_paths import RESIDENT

# The sum over a line calls a function at every point, which hands its array on
# to a routine that reads it.
# Both declare the array from -1; the nest has an array of the same name that
# starts at 3, and hands them another one.
GRADS = RESIDENT / "helper_arrays/grads/grads.f90"

MAIN = RESIDENT / "helper_arrays/grads/graded.f90"


# Two callers hand the same data to the same helper with different origins.
# The same coordinates must read different elements.
POINTS = RESIDENT / "helper_arrays/points/grads.f90"

POINTS_MAIN = RESIDENT / "helper_arrays/points/graded.f90"
