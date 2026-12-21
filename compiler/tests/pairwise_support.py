"""Check pair coverage and select cases for parameterized tests."""

import os
from collections.abc import Iterable
from itertools import combinations


def _collect_pairs(cases):
    return {
        pair
        for case in cases
        for pair in combinations(case._asdict().items(), 2)
    }


def _check_rows(rows, name):
    assert rows, f"Empty {name}"
    assert len(set(rows)) == len(rows), f"Duplicate rows in {name}"


class PairwiseCases[Case: tuple]:
    """Use one NamedTuple per valid combination of hashable field values."""

    def __init__(
        self,
        *,
        valid: Iterable[Case],
        defaults: Iterable[Case],
        exhaustive_env: str,
    ):
        self.valid = tuple(valid)
        self.defaults = tuple(defaults)
        self.exhaustive_env = exhaustive_env

    def assert_coverage(self, *, required: Iterable[Case] = ()):
        """Require every valid pair and every listed regression in defaults."""
        _check_rows(self.valid, "valid cases")
        _check_rows(self.defaults, "defaults")
        assert len(self.valid[0]) >= 2, (
            "Pair coverage needs at least two fields"
        )
        invalid = set(self.defaults) - set(self.valid)
        assert not invalid, f"Invalid defaults {invalid}"

        missing = _collect_pairs(self.valid) - _collect_pairs(self.defaults)
        if missing:
            descriptions = sorted(
                f"{left}={x!r}, {right}={y!r}"
                for (left, x), (right, y) in missing
            )
            raise AssertionError("Missing pairs\n" + "\n".join(descriptions))

        omitted = set(required) - set(self.defaults)
        assert not omitted, f"Missing regressions {omitted}"

    def select(
        self, *, sample: Iterable[Case] | None = None
    ) -> tuple[Case, ...]:
        """Expand defaults or a smaller sample when exhaustive mode is on."""
        rows = self.defaults
        if sample is not None:
            rows = tuple(sample)
            _check_rows(rows, "sample")
            outside = set(rows) - set(self.defaults)
            assert not outside, f"Sample outside defaults {outside}"

        if os.environ.get(self.exhaustive_env) == "1":
            return self.valid
        return rows
