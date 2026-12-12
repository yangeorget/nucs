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
import numpy as np
import pytest

from nucs.constants import DECISION_EQ, DECISION_GT, DECISION_LE, LOG_LEVEL_ERROR, SAVED_VALUE_NONE
from nucs.examples.queens.queens_problem import QueensProblem
from nucs.heuristics.domain.saved_value_dom_heuristic import saved_value_dom_heuristic
from nucs.heuristics.heuristics import DOM_HEURISTIC_SAVED_VALUE
from nucs.problems.problem import Problem
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.searches import Search
from nucs.solvers.tree_search_solver import TreeSearchSolver


class TestSavedValueDomHeuristic:
    @pytest.mark.parametrize(
        "domain,saved_value,expected",
        [
            ((0, 9), SAVED_VALUE_NONE, (DECISION_LE, 4)),  # no saved value: the lower half
            ((0, 9), 6, (DECISION_EQ, 6)),  # inside the domain: x = the saved value
            ((2, 9), 2, (DECISION_LE, 2)),  # at the lower bound: x = min
            ((2, 9), -3, (DECISION_LE, 2)),  # below the domain: the nearest bound
            ((2, 9), 9, (DECISION_GT, 8)),  # at the upper bound: x = max
            ((2, 9), 40, (DECISION_GT, 8)),  # above the domain: the nearest bound
        ],
    )
    def test_saved_value_dom_heuristic(
        self, domain: tuple[int, int], saved_value: int, expected: tuple[int, int]
    ) -> None:
        domains = np.array([domain], dtype=np.int32)
        saved_values = np.array([saved_value], dtype=np.int64)
        params = np.empty((1, 0), dtype=np.int64)
        assert tuple(saved_value_dom_heuristic(domains, 0, saved_values, params)) == expected

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    def test_first_solution_follows_the_saved_values(self, solver_class: type[TreeSearchSolver]) -> None:
        # through the compiled pointer of the solver: a negative saved value must survive the int32 pair, and a value
        # above the domain gives its upper bound
        solver = solver_class(
            Problem([(0, 9), (-5, -1), (0, 9)]),
            searches=[Search(dom_heuristic=DOM_HEURISTIC_SAVED_VALUE)],
            log_level=LOG_LEVEL_ERROR,
        )
        solver.saved_values[:] = [7, -2, 12]
        assert next(solver.solve()).tolist() == [7, -2, 9]

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    def test_solution_is_saved(self, solver_class: type[TreeSearchSolver]) -> None:
        solver = solver_class(QueensProblem(6), log_level=LOG_LEVEL_ERROR)
        assert (solver.saved_values == SAVED_VALUE_NONE).all()
        solution = next(solver.solve())
        assert solver.saved_values.tolist() == solution.tolist()
