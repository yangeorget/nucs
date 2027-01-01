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
# Copyright 2024-2027 - Yan Georget
###############################################################################
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nucs.fzn.model import build_model
from nucs.fzn.parser import parse
from nucs.fzn.runner import run
from nucs.fzn.search_annotations import uses_lcg
from nucs.numba_helper import NUMBA_DISABLE_JIT

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
from jit_activity import watch_jit
from warm_cache import warm

# the time of warm() and of the runs in a new process; warm() alone takes about 70 s on a cold cache
CHILD_TIMEOUT_S = 600


def mycielski_edges(vertex_nb: int) -> list[tuple[int, int]]:
    """
    Returns the edges of the Mycielski graph with vertex_nb vertices (2, 5, 11, 23, ...), built from an edge.

    :param vertex_nb: the number of vertices
    :type vertex_nb: int

    :return: the edges
    :rtype: list[tuple[int, int]]
    """
    n, edges = 2, [(0, 1)]
    while n < vertex_nb:
        # a copy n + i of each vertex i, joined to the neighbors of i, and a vertex 2n joined to each copy
        edges = edges + [(u, n + v) for u, v in edges] + [(n + u, v) for u, v in edges]
        edges += [(n + i, 2 * n) for i in range(n)]
        n = 2 * n + 1
    assert n == vertex_nb
    return edges


# a coloring of the Mycielski graph M5 (23 vertices, chromatic number 5) that minimizes the largest color: constraints
# that warm() does not have, and enough failures for the restarts of the free search
MYCIELSKI_VERTEX_NB = 23
COLORING_FZN = "\n".join(
    [
        *(f"var 1..{MYCIELSKI_VERTEX_NB}: c{v} :: output_var;" for v in range(MYCIELSKI_VERTEX_NB)),
        f"var 1..{MYCIELSKI_VERTEX_NB}: m :: output_var;",
        *(f"constraint int_ne(c{u}, c{v});" for u, v in mycielski_edges(MYCIELSKI_VERTEX_NB)),
        # a clause that always holds: LcgSolver loads the clauses of the model before its first conflict
        "var bool: b;",
        "constraint bool_clause([b], [b]);",
        f"constraint array_int_maximum(m, [{', '.join(f'c{v}' for v in range(MYCIELSKI_VERTEX_NB))}]);",
        "solve minimize m;",
    ]
)
# the coloring with a Large Neighborhood Search: the restarts after a solution fix a neighborhood (fix_at_root)
COLORING_LNS_FZN = COLORING_FZN.replace(
    "solve minimize m;",
    f"solve :: relax_and_reconstruct([{', '.join(f'c{v}' for v in range(MYCIELSKI_VERTEX_NB))}], 80) minimize m;",
)
# a 3 x 3 magic square: a satisfaction with an all_different and linear sums
MAGIC_SQUARE_FZN = "\n".join(
    [
        "array [1..9] of var 1..9: s :: output_array([1..9]);",
        "constraint fzn_all_different_int(s);",
        *(f"constraint int_lin_eq([1, 1, 1], [s[{a}], s[{b}], s[{c}]], 15);" for a, b, c in [
            (1, 2, 3), (4, 5, 6), (7, 8, 9), (1, 4, 7), (2, 5, 8), (3, 6, 9), (1, 5, 9), (3, 5, 7)
        ]),
        "solve satisfy;",
    ]
)  # fmt: skip


class TestWarmCache:
    # the new process compiles everything on a cold cache, which took about 2 minutes in each CI job of the suite: the
    # CI runs this test in its own job, in parallel (.github/workflows/test.yml)
    @pytest.mark.warm_cache
    @pytest.mark.skipif(bool(NUMBA_DISABLE_JIT), reason="without the JIT, there is nothing to warm")
    def test_fzn_runs_after_warm_up_need_no_jit(self) -> None:
        # in a new process, which has loaded nothing: in the process of the suite, the tests before this one have
        # loaded the functions of LcgSolver and of the optimization, and a gap in warm() would not show
        completed = subprocess.run(
            [sys.executable, __file__], capture_output=True, text=True, check=True, timeout=CHILD_TIMEOUT_S
        )
        lock_nb, compile_nb = json.loads(completed.stdout.strip().splitlines()[-1])
        assert lock_nb == 0, f"{lock_nb} events of the JIT, {compile_nb} compilations"


def jit_events_after_warm_up() -> tuple[int, int]:
    """
    Runs warm(), then fzn-nucs runs in its modes on models that warm() does not solve, and counts the JIT events of
    these runs: warm() loads all that it compiles into the process, so an event is a function that warm() does not
    compile (27 LcgSolver functions did, when warm() used only BacktrackSolver).

    :return: the number of the events of the compiler lock (loads and compilations), and of the compilations
    :rtype: tuple[int, int]
    """
    warm()
    modes = [(False, False, None), (True, False, None), (False, False, True), (False, True, None)]
    # only the search of the model uses a neighborhood, with each solver: -f ignores the annotation
    runs = [(fzn, *mode) for fzn in (COLORING_FZN, MAGIC_SQUARE_FZN) for mode in modes]
    runs += [(COLORING_LNS_FZN, False, False, None), (COLORING_LNS_FZN, False, False, True)]
    with watch_jit() as activity:
        for fzn, all_solutions, free_search, lcg in runs:
            run(
                build_model(parse(fzn), uses_lcg(free_search, lcg), free_search),
                io.StringIO(),
                all_solutions=all_solutions,
                statistics=True,
                free_search=free_search,
                lcg=lcg,
                time_limit_ms=1000,
            )
    return activity.lock_nb, activity.compile_nb


if __name__ == "__main__":
    print(json.dumps(jit_events_after_warm_up()))
