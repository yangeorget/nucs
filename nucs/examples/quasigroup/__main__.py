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
import argparse

from nucs.examples.default_argument_parser import DefaultArgumentParser, run_solver, solver_kwargs_from_args
from nucs.examples.quasigroup.quasigroup_problem import QuasigroupProblem
from nucs.heuristics.heuristics import DOM_HEURISTIC_SPLIT_LOW, VAR_HEURISTIC_DOM_WDEG
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.searches import Search

# Run: NUMBA_CACHE_DIR=.numba/cache python -m nucs.examples.quasigroup -n 10 --symmetry-breaking
if __name__ == "__main__":
    parser = DefaultArgumentParser()
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--idempotent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kind", type=int, choices=[3, 4, 5, 6, 7], default=5)
    args = parser.parse_args()
    problem = QuasigroupProblem(args.kind, args.n, args.idempotent, args.symmetry_breaking)
    # dom/wdeg is the most robust over the kinds 4 to 7. On kind 5, smallest_domain is faster (594 ms instead of 2,363
    # ms at n=12, --var-heuristic SMALLEST_DOMAIN); on the other kinds it is slower.
    run_solver(
        BacktrackSolver(
            problem,
            **solver_kwargs_from_args(
                args,
                searches=[
                    Search(
                        decision_variables=range(args.n * args.n),
                        var_heuristic=VAR_HEURISTIC_DOM_WDEG,
                        dom_heuristic=DOM_HEURISTIC_SPLIT_LOW,
                    )
                ],
            ),
        ),
        args,
    )
