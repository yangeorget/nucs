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

from nucs.examples.default_argument_parser import DefaultArgumentParser, run_solver, solver_kwargs_from_args
from nucs.examples.sports_tournament_scheduling.sports_tournament_scheduling_problem import (
    SportsTournamentSchedulingProblem,
)
from nucs.heuristics.heuristics import VAR_HEURISTIC_MIN_EARLIEST_START
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.searches import Search

# Run: NUMBA_CACHE_DIR=.numba/cache python -m nucs.examples.sports_tournament_scheduling -n 8
if __name__ == "__main__":
    parser = DefaultArgumentParser()
    parser.add_argument("-n", type=int, default=8)
    args = parser.parse_args()
    problem = SportsTournamentSchedulingProblem(args.n, args.symmetry_breaking)
    run_solver(
        BacktrackSolver(
            problem,
            # smallest min first, with last-conflict: 81 choices instead of 477 at n=8 against dom/wdeg, and 1.5 s at
            # n=14 where dom/wdeg does not finish in 20 s (tests/examples/test_sports_tournament_scheduling.py)
            **solver_kwargs_from_args(
                args, searches=[Search(var_heuristic=VAR_HEURISTIC_MIN_EARLIEST_START)], last_conflict=True
            ),
        ),
        args,
    )
