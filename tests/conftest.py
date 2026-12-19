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
import io

import pytest

from nucs.fzn.model import build_model
from nucs.fzn.parser import parse
from nucs.fzn.runner import run
from nucs.numba_helper import NUMBA_DISABLE_JIT

# a small optimization, which compiles the search loop of each solver and its objective bound
SEARCH_LOOPS_FZN = """var 0..9: x :: output_var;
var 0..9: y :: output_var;
var 0..18: z :: output_var;
constraint int_lin_eq([1, 1, -1], [x, y, z], 0);
constraint int_ne(x, y);
solve minimize z;
"""


@pytest.fixture(scope="session", autouse=True)
def compiled_search_loops() -> None:
    """
    Compiles the search loops of BacktrackSolver and LcgSolver in each test process, before the first test.

    With a cold Numba cache, the first solve of a process compiles its search loop: about 3 s for BacktrackSolver and
    15 s for LcgSolver locally, and much more on a CI runner where the pytest-xdist workers compile at the same time.
    A test with a time budget that ran first in its process paid this compilation inside its budget: a differential
    seed with a budget of 60 s returned UNKNOWN on CI. The tests compile these loops anyway; this only does it before
    any budget starts.
    """
    if NUMBA_DISABLE_JIT:
        return
    for lcg in (False, True):
        run(build_model(parse(SEARCH_LOOPS_FZN)), io.StringIO(), lcg=lcg)
