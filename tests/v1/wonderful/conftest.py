# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests: skip the global GPU cleanup fixture from tests/conftest.py
(it crashes on non-CUDA hosts, e.g. macOS/MPS)."""

import pytest


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    return False
