"""
A table whose elements each have a list of points: the sources of the list
tests.
"""

from compiler.tests.source_paths import RESIDENT

# Each element of table points at an array that also has a name of its own, at a
# part of one, at an empty one or at every other element of one.
# step is host code between the entries: it changes and reads the arrays by
# their names, and through a pointer that is no element of a table.
LISTS = RESIDENT / "lists/lists.f90"

MAIN = RESIDENT / "lists/listing.f90"
