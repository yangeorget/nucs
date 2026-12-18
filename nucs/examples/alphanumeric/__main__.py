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
import json

from nucs.examples.alphanumeric.alphanumeric_problem import AlphanumericProblem
from nucs.examples.default_argument_parser import DefaultArgumentParser, run_solver, solver_kwargs_from_args
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver

# Run: NUMBA_CACHE_DIR=.numba/cache python -m nucs.examples.alphanumeric
if __name__ == "__main__":
    parser = DefaultArgumentParser()
    parser.add_argument("--dataset", default="datasets/examples/alphanumeric/alpha.json")
    args = parser.parse_args()
    with open(args.dataset, "r") as json_file:
        dataset = json.load(json_file)
        problem = AlphanumericProblem(dataset)
        # last-conflict: 112 choices instead of 3,071 on alpha.json (tests/examples/test_alphanumeric.py)
        run_solver(BacktrackSolver(problem, **solver_kwargs_from_args(args, last_conflict=True)), args)
