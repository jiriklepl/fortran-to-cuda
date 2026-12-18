"""Fixtures that the compiler's tests share."""

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def build_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    The **Build cache** that every test worker of this run shares.

    Under pytest-xdist each worker's base directory lies in the run's, where
    the cache goes.
    """
    root = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        root = root.parent
    return root / "build-cache"
