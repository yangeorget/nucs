###############################################################################
# __   _            _____    _____
# | \ | |          / ____|  / ____|
# |  \| |  _   _  | |      | (___
# | . ` | | | | | | |       \___ \
# | |\  | | |_| | | |____   ____) |
# |_| \_|  \__,_|  \_____| |_____/
#
# Fast constraint solving in Python  - https://github.com/yangeorget/nucs
#
# Copyright 2024-2026 - Yan Georget
###############################################################################
import pytest

from nucs.numba_helper import NUMBA_DISABLE_JIT

# A case that runs only with the JIT. The CI runs the suite without the JIT under coverage, and the large example
# instances took most of that time. Give this mark only to a large case of a test that keeps smaller cases: they run the
# same code, so the coverage does not change.
SLOW_WITHOUT_JIT = pytest.mark.skipif(
    bool(NUMBA_DISABLE_JIT), reason="too slow without the JIT; a smaller case of the same test runs the same code"
)
