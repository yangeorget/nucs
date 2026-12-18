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
from nucs.examples.magic_sequence.magic_sequence_problem import MagicSequenceProblem
from nucs.heuristics.heuristics import DOM_HEURISTIC_SPLIT_HIGH
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.searches import Search

# Run: NUMBA_CACHE_DIR=.numba/cache python -m nucs.examples.magic_sequence -n 100
if __name__ == "__main__":
    parser = DefaultArgumentParser()
    parser.add_argument("-n", type=int, default=100)
    parser.add_argument("--model-r1", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--model-r2", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    problem = MagicSequenceProblem(args.n, args.model_r1, args.model_r2)
    # Most counts are 0: the upper half first removes the large counts. 9 ms instead of 105 ms at n=100, and 0.6 s at
    # n=500 where min_value does not finish in 20 s (tests/examples/test_magic_sequence.py). Last-conflict: after a
    # failure, the search corrects the wrong count of a small value first.
    searches = [Search(dom_heuristic=DOM_HEURISTIC_SPLIT_HIGH)]
    run_solver(BacktrackSolver(problem, **solver_kwargs_from_args(args, searches=searches, last_conflict=True)), args)
