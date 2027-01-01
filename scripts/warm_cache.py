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
"""
Warms the Numba cache for all the @njit code of NuCS.

Run it once with NUMBA_CACHE_DIR on a persistent directory (for example when the Docker image is built), so that no JIT
occurs at solve time.

The solver compiles each propagator, explain function, heuristic and consistency algorithm for an explicit signature
(``addresses_from_functions``), and Numba keys the cache by function and signature: so the warm-up compiles them with the
same signatures as the solvers. A call with example arrays would infer another signature, and the cache would miss.

Solves compile the rest: the search loops, and the functions that the solvers call from Python. Some run only at an
event (a solution, a restart, a growth, a clause reduction), so the runner solves small models in each mode of fzn-nucs,
and a pigeonhole model gives LcgSolver 15,000 conflicts. tests/scripts/test_warm_cache.py checks the modes of fzn-nucs,
and compare_solvers.py notes each run that adds a file to the cache.
"""

import io

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.fzn.model import build_model
from nucs.fzn.parser import parse
from nucs.fzn.runner import run
from nucs.fzn.search_annotations import uses_lcg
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

# 9 pigeons in 8 holes: LcgSolver needs about 15,000 conflicts to prove it, so the clause reduction runs and the stores
# grow
PIGEON_NB = 9
# an optimization model, so that the solvers compile the objective bound and the walk to the optimum; its clause goes to
# the clause store of LcgSolver, which links the watches before the search
OPTIMIZATION_FZN = """var 0..9: x :: output_var;
var 0..9: y :: output_var;
var 0..18: z :: output_var;
var bool: b;
var bool: c;
constraint int_lin_eq([1, 1, -1], [x, y, z], 0);
constraint int_ne(x, y);
constraint int_lin_le([-1, -2], [x, y], -7);
constraint bool_clause([b, c], []);
solve :: int_search([x, y], input_order, indomain_min, complete) minimize z;
"""
# the modes of fzn-nucs: the search of the model with each solver, all the solutions, and the free search
FZN_MODES: list[tuple[bool, bool, bool | None]] = [  # all_solutions, free_search, lcg
    (False, False, None),
    (True, False, None),
    (False, False, True),
    (False, True, None),
    (False, True, False),
]


def warm() -> None:
    """
    Compiles every propagator, explain function, heuristic and consistency algorithm with the signatures of the solvers,
    then the search loops and their helpers by solves in each mode of fzn-nucs.
    """
    # compile each function for the signature that the solvers use (see TreeSearchSolver.__init__ and
    # LcgSolver.__init__)
    addresses_from_functions(COMPUTE_DOMAINS_FCTS, SIGN_COMPUTE_DOMAINS)
    addresses_from_functions(GET_TRIGGERS_FCTS, SIGN_GET_TRIGGERS)
    addresses_from_functions(EXPLAIN_FCTS, SIGN_EXPLAIN)
    addresses_from_functions(VAR_HEURISTIC_FCTS, SIGN_VAR_HEURISTIC)
    addresses_from_functions(DOM_HEURISTIC_FCTS, SIGN_DOM_HEURISTIC)
    addresses_from_functions(CONSISTENCY_ALG_FCTS, SIGN_CONSISTENCY_ALG)
    # a small solve compiles the remaining @njit code as the run time does
    problem = Problem([(0, 3)] * 4)
    problem.add_propagator(ALG_ALLDIFFERENT, range(4))
    next(BacktrackSolver(problem, log_level="ERROR").solve(), None)
    # OPTIM_RESET applies the bound at the root from Python, as a restart does
    BacktrackSolver(problem, log_level="ERROR").find_best(0, DOMAIN_MIN, OPTIM_RESET)
    # OPTIM_RESET also fixes a neighborhood after each solution (fix_at_root); a small FlatZinc model gets no restart.
    # Maximize: the first solution of the minimization is optimal, and the bound fails before the fixing.
    BacktrackSolver(problem, neighborhood=RandomNeighborhood(range(4), 50), log_level="ERROR").find_best(
        0, DOMAIN_MAX, OPTIM_RESET
    )
    for fzn in (pigeonhole_fzn(PIGEON_NB), OPTIMIZATION_FZN):
        for all_solutions, free_search, lcg in FZN_MODES:
            run(
                build_model(parse(fzn), uses_lcg(free_search, lcg), free_search),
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
