"""
A nest that sums into the elements of a profile while it moves values between
planes: the sources of its tests.
"""

from compiler.tests.source_paths import RESIDENT

# Every other plane gives a part of each element to the plane above and adds the
# parts to its element of the profile; the planes between follow.
# A part is half of a small multiple of a half, of a quarter in the next call
# and so on: every sum of them is exact, so that no order of a sum shows.
SUMS_SOURCE = RESIDENT / "element_sums/sums.f90"
SUMS = SUMS_SOURCE.read_text()

MAIN = RESIDENT / "element_sums/summing.f90"
