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

from nucs.constants import LOG_LEVEL_ERROR
from nucs.examples.queens.queens_problem import QueensProblem
from nucs.heuristics.heuristics import VAR_HEURISTIC_ACTIVITY, VAR_HEURISTIC_SMALLEST_DOMAIN
from nucs.heuristics.variable.activity_var_heuristic import activity_var_heuristic
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.searches import Search
from nucs.statistics import STATS_IDX_SOLUTION_NB, STATS_IDX_SOLVER_CHOICE_NB
from tests.heuristics.variable.var_heuristic_test import call_var_heuristic


class TestActivityVarHeuristic:
    @pytest.mark.parametrize(
        "domains,activities,expected",
        [
            ([(0, 9), (0, 9), (0, 9)], [1, 3, 2], 1),  # the highest activity
            ([(0, 9), (0, 9), (0, 9)], [1, 3, 3], 1),  # a tie on the activity and the domain: the first variable
            ([(0, 9), (0, 5), (0, 5)], [3, 3, 3], 1),  # a tie on the activity: the smallest domain
            ([(0, 9), (2, 2), (0, 9)], [1, 5, 2], 2),  # a bound variable is never chosen, whatever its activity
            ([(0, 1), (0, 9)], [1e-90, 1e-80], 1),  # rescaled activities: the activity first, then the domain
            ([(3, 3), (7, 7)], [1, 1], -1),  # all the variables are bound
        ],
    )
    def test_activity_var_heuristic(
        self, domains: list[tuple[int, int]], activities: list[float], expected: int
    ) -> None:
        assert call_var_heuristic(activity_var_heuristic, domains, activities=activities) == expected

    def test_backtrack_solver_without_activities_chooses_as_smallest_domain(self) -> None:
        # nothing raises the activities of BacktrackSolver: they stay equal, and the tie goes to the smallest domain
        def solve(var_heuristic: int) -> tuple[int, int]:
            solver = BacktrackSolver(
                QueensProblem(8), searches=[Search(var_heuristic=var_heuristic)], log_level=LOG_LEVEL_ERROR
            )
            solver.solve_all()
            return solver.statistics[STATS_IDX_SOLUTION_NB], solver.statistics[STATS_IDX_SOLVER_CHOICE_NB]

        assert solve(VAR_HEURISTIC_ACTIVITY) == solve(VAR_HEURISTIC_SMALLEST_DOMAIN)

    def test_lcg_solver_finds_all_the_solutions(self) -> None:
        # the activities change the tree at each conflict, not the solutions
        solver = LcgSolver(
            QueensProblem(6), searches=[Search(var_heuristic=VAR_HEURISTIC_ACTIVITY)], log_level=LOG_LEVEL_ERROR
        )
        solver.solve_all()
        assert solver.statistics[STATS_IDX_SOLUTION_NB] == 4
        assert (solver.variable_activity[:6] > 1).any()  # the conflicts raised activities
