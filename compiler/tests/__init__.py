"""Keep pytest's assertion checks and diagnostics in shared test helpers."""

import pytest

pytest.register_assert_rewrite(
    "compiler.tests.resident_application_support",
    "compiler.tests.resident_index_support",
    "compiler.tests.scoped_runtime_support",
)
