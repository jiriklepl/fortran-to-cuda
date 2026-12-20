"""
DIRECT uses exact DMA operations and preserves sparse mirrors and host holes.
"""

import os

import pytest

from compiler.tests.scoped_runtime_support import run_client
from compiler.tests.source_paths import SCOPED


@pytest.fixture(scope="module", name="direct_executable")
def build_direct_executable(tmp_path_factory, scoped_cuda):
    directory = tmp_path_factory.mktemp("direct_executable")
    return scoped_cuda.build_scoped_client(
        directory, SCOPED / "direct_copy.cu", options=("-O3",)
    )


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["normal", "bytes", "budget"])
def test_direct_transport_exact_mirrors_without_staging(
    direct_executable, mode
):
    run_client(
        direct_executable, mode, {**os.environ, "FORT_RUNTIME_TRACE": "1"}
    )
