"""Pair coverage for a family of array declarations."""

from itertools import product
from typing import NamedTuple

import pytest

from compiler.tests.pairwise_support import PairwiseCases


class Declaration(NamedTuple):
    rank: int
    lower_bound: int
    allocatable: bool


VALID = tuple(
    Declaration(*values) for values in product((1, 2), (0, 1), (False, True))
)
DEFAULTS = (
    Declaration(1, 0, False),
    Declaration(1, 1, True),
    Declaration(2, 0, True),
    Declaration(2, 1, False),
)


def test_defaults_cover_pairs_without_exhausting_combinations(monkeypatch):
    cases = PairwiseCases(
        valid=iter(VALID), defaults=DEFAULTS, exhaustive_env="TEST_ALL"
    )
    cases.assert_coverage()

    monkeypatch.delenv("TEST_ALL", raising=False)
    assert cases.select() == DEFAULTS
    assert cases.select(sample=DEFAULTS[:2]) == DEFAULTS[:2]

    monkeypatch.setenv("TEST_ALL", "1")
    assert cases.select() == VALID
    assert cases.select(sample=DEFAULTS[:2]) == VALID


def test_new_level_reports_missing_pairs_by_field():
    cases = PairwiseCases(
        valid=(*VALID, Declaration(3, 0, True)),
        defaults=DEFAULTS,
        exhaustive_env="TEST_ALL",
    )
    with pytest.raises(AssertionError, match="rank=3.*lower_bound=0"):
        cases.assert_coverage()


def test_excluded_combinations_create_no_coverage_requirement():
    valid = tuple(case for case in VALID if case.rank == 1 or case.allocatable)
    cases = PairwiseCases(
        valid=valid, defaults=valid, exhaustive_env="TEST_ALL"
    )
    cases.assert_coverage()


def test_pair_coverage_alone_cannot_replace_known_regression():
    cases = PairwiseCases(
        valid=VALID, defaults=DEFAULTS, exhaustive_env="TEST_ALL"
    )
    with pytest.raises(AssertionError, match="Missing regression"):
        cases.assert_coverage(required=[Declaration(2, 1, True)])


@pytest.mark.parametrize(
    ("defaults", "message"),
    [
        ((*DEFAULTS, DEFAULTS[0]), "Duplicate"),
        ((*DEFAULTS, Declaration(3, 0, False)), "Invalid"),
    ],
)
def test_defaults_must_be_unique_and_valid(defaults, message):
    cases = PairwiseCases(
        valid=VALID, defaults=defaults, exhaustive_env="TEST_ALL"
    )
    with pytest.raises(AssertionError, match=message):
        cases.assert_coverage()


def test_sample_stays_within_defaults_even_in_exhaustive_mode(monkeypatch):
    cases = PairwiseCases(
        valid=VALID, defaults=DEFAULTS, exhaustive_env="TEST_ALL"
    )
    monkeypatch.setenv("TEST_ALL", "1")
    with pytest.raises(AssertionError, match="Sample outside defaults"):
        cases.select(sample=[Declaration(2, 1, True)])
