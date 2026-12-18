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
"""
Warms the Numba JIT cache for all of NuCS's @njit code.

Run once with NUMBA_CACHE_DIR pointing at a persistent directory (e.g. at Docker build time) so that every
propagator, every explain function, every variable/value heuristic and the consistency algorithm are compiled and
cached ahead of time, and no JIT happens at solve time.

The solver does not call these functions directly: it compiles each one for a fixed explicit signature via
``_get_wrapper_address`` (so it can dispatch through a function pointer). Numba keys cached artifacts by
function *and* signature, so the warm-up MUST compile with those same explicit signatures -- calling the
functions with example arrays would infer a different (e.g. C-contiguous) signature and the cache would miss
at run time. We therefore compile each function exactly as :class:`BacktrackSolver` and :class:`LcgSolver` do.

The rest is compiled by solves: the search loops of the two solvers, and the functions that the solvers call from
Python. Some of these run only at an event: a solution, a restart, the growth of a store, the reduction of the
learned clauses (after REDUCTION_FIRST conflicts). The FlatZinc runner solves small models in each mode of fzn-nucs,
and a pigeonhole model gives LcgSolver more than 15,000 conflicts. A function that only an event calls, and that
the warm-up does not reach, compiles in the timed run that reaches it: tests/scripts/test_warm_cache.py checks the
modes of fzn-nucs, and compare_solvers.py notes each run that adds a file to the cache.
"""

import io

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.fzn.model import build_model
from nucs.fzn.parser import parse
from nucs.fzn.runner import run
from nucs.heuristics.heuristics import DOM_HEURISTIC_FCTS, SIGN_DOM_HEURISTIC, SIGN_VAR_HEURISTIC, VAR_HEURISTIC_FCTS
from nucs.numba_helper import addresses_from_functions
from nucs.problems.problem import Problem
from nucs.propagators.propagators import (
    ALG_ALLDIFFERENT,
    COMPUTE_DOMAINS_FCTS,
    EXPLAIN_FCTS,
    GET_TRIGGERS_FCTS,
    SIGN_COMPUTE_DOMAINS,
    SIGN_EXPLAIN,
    SIGN_GET_TRIGGERS,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.backtrack.consistency_algorithms import CONSISTENCY_ALG_FCTS, SIGN_CONSISTENCY_ALG
from nucs.solvers.neighborhoods import RandomNeighborhood
from nucs.solvers.solver import OPTIM_RESET

# 9 pigeons in 8 holes: unsatisfiable, and LcgSolver needs about 15,000 conflicts (0.1 s) to prove it, so the
# reduction of the learned clauses runs and the stores grow
PIGEON_NB = 9
# an optimization model, so that the solvers compile the objective bound and the walk to the optimum
OPTIMIZATION_FZN = """var 0..9: x :: output_var;
var 0..9: y :: output_var;
var 0..18: z :: output_var;
constraint int_lin_eq([1, 1, -1], [x, y, z], 0);
constraint int_ne(x, y);
constraint int_lin_le([-1, -2], [x, y], -7);
solve :: int_search([x, y], input_order, indomain_min, complete) minimize z;
"""
# the modes of fzn-nucs (see nucs.fzn.runner.run): the search of the model with each solver, all the solutions, and
# the free search (LcgSolver with the activities, the saved values, last-conflict and restarts)
FZN_MODES: list[tuple[bool, bool, bool | None]] = [  # all_solutions, free_search, lcg
    (False, False, None),
    (True, False, None),
    (False, False, True),
    (False, True, None),
    (False, True, False),
]


def warm() -> None:
    """
    Compiles and caches every propagator, explain function, heuristic and consistency algorithm with the solver's
    signatures, then the search loops and their helpers by solves in each mode of fzn-nucs.
    """
    # Compile each function for the exact signature the solvers dispatch through (see TreeSearchSolver.__init__ and
    # LcgSolver.__init__).
    addresses_from_functions(COMPUTE_DOMAINS_FCTS, SIGN_COMPUTE_DOMAINS)
    addresses_from_functions(GET_TRIGGERS_FCTS, SIGN_GET_TRIGGERS)
    addresses_from_functions(EXPLAIN_FCTS, SIGN_EXPLAIN)
    addresses_from_functions(VAR_HEURISTIC_FCTS, SIGN_VAR_HEURISTIC)
    addresses_from_functions(DOM_HEURISTIC_FCTS, SIGN_DOM_HEURISTIC)
    addresses_from_functions(CONSISTENCY_ALG_FCTS, SIGN_CONSISTENCY_ALG)
    # A tiny solve with the Python API compiles the remaining @njit glue (typed-list builders, choice-point and
    # bucket helpers) exactly as it is compiled at run time.
    problem = Problem([(0, 3)] * 4)
    problem.add_propagator(ALG_ALLDIFFERENT, range(4))
    next(BacktrackSolver(problem, log_level="ERROR").solve(), None)
    # OPTIM_RESET applies the bound at the root from Python (_tighten_root), as a restart of an optimization does
    BacktrackSolver(problem, log_level="ERROR").find_best(0, DOMAIN_MIN, OPTIM_RESET)
    # OPTIM_RESET also fixes a neighborhood at the root after each solution (fix_at_root). fzn-nucs does it at the
    # restarts of relax_and_reconstruct, and a small model does not get to a restart. This solve maximizes x0: when
    # it minimizes x0, the first solution is optimal, and the bound fails before the solver fixes a neighborhood.
    BacktrackSolver(problem, neighborhood=RandomNeighborhood(range(4), 50), log_level="ERROR").find_best(
        0, DOMAIN_MAX, OPTIM_RESET
    )
    for fzn in (pigeonhole_fzn(PIGEON_NB), OPTIMIZATION_FZN):
        for all_solutions, free_search, lcg in FZN_MODES:
            run(
                build_model(parse(fzn)),
                io.StringIO(),
                all_solutions=all_solutions,
                statistics=True,
                free_search=free_search,
                lcg=lcg,
            )


def pigeonhole_fzn(pigeon_nb: int) -> str:
    """
    Returns the FlatZinc of the pigeonhole problem: pigeon_nb pigeons, pigeon_nb - 1 holes, one int_ne for each pair.

    :param pigeon_nb: the number of pigeons
    :type pigeon_nb: int

    :return: the FlatZinc
    :rtype: str
    """
    lines = [f"var 1..{pigeon_nb - 1}: x{i} :: output_var;" for i in range(pigeon_nb)]
    lines += [f"constraint int_ne(x{i}, x{j});" for i in range(pigeon_nb) for j in range(i + 1, pigeon_nb)]
    lines.append("solve satisfy;")
    return "\n".join(lines)


if __name__ == "__main__":
    warm()
