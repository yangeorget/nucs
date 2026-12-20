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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.examples.golomb.golomb_problem import GolombProblem
from nucs.examples.queens.queens_problem import QueensProblem
from nucs.problems.problem import Problem
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.neighborhoods import RandomNeighborhood, fix_at_root
from nucs.solvers.restart_policies import RESTART_CONSTANT, RESTART_LUBY, RestartPolicy
from nucs.solvers.solver import OPTIM_PRUNE, OPTIM_RESET
from nucs.statistics import STATS_IDX_SOLVER_BACKTRACK_NB, STATS_IDX_SOLVER_CHOICE_NB, STATS_IDX_SOLVER_RESTART_NB

GOLOMB_MARK_NB = 6
GOLOMB_LENGTH = 17  # the optimal length of a Golomb ruler of 6 marks
QUEENS_NB = 6
QUEENS_SOLUTION_NB = 4


class TestNeighborhoods:
    @pytest.mark.parametrize("fix_percentage,seed", [(-1, 0), (101, 0), (50, -1)])
    def test_random_neighborhood_rejects_wrong_values(self, fix_percentage: int, seed: int) -> None:
        with pytest.raises(ValueError):
            RandomNeighborhood([0, 1], fix_percentage, seed)

    @pytest.mark.parametrize("fix_percentage,expected_nb", [(0, 0), (100, 50)])
    def test_draw_at_the_limits(self, fix_percentage: int, expected_nb: int) -> None:
        neighborhood = RandomNeighborhood(range(50), fix_percentage)
        assert len(neighborhood.draw(neighborhood.generator())) == expected_nb

    def test_draw_is_the_same_for_each_search(self) -> None:
        neighborhood = RandomNeighborhood(range(50), 50, seed=7)
        first, second = neighborhood.generator(), neighborhood.generator()
        for _ in range(5):
            assert np.array_equal(neighborhood.draw(first), neighborhood.draw(second))

    def test_fix_at_root(self) -> None:
        # x0 is narrowed; 9 is outside the domain of x1, which keeps it; x2 is already fixed, which does not count
        solver = BacktrackSolver(Problem([(0, 5), (0, 5), (3, 3)]), log_level="ERROR")
        narrowed_nb = fix_at_root(
            solver.state,
            solver.utrail_log,
            solver.utrail_top,
            solver.utrail_indices,
            np.array([0, 1, 2], dtype=np.int64),
            np.array([2, 9, 3], dtype=np.int64),
        )
        assert narrowed_nb == 1
        assert [solver.state[2 * x : 2 * x + 2].tolist() for x in range(3)] == [[2, 2], [0, 5], [3, 3]]
        # the next return to the root undoes the fixing
        solver._reset_to_root()
        assert solver.state[0:2].tolist() == [0, 5]

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    @pytest.mark.parametrize("mode", [OPTIM_PRUNE, OPTIM_RESET])
    def test_find_best_proves_the_optimum(self, solver_class: type[BacktrackSolver | LcgSolver], mode: str) -> None:
        # a descent with no fixing searches all the space: with 15 variables at 20%, one restart in 28 has none, and the
        # search proves the optimum when that descent is long enough (constant limits would never be)
        problem = GolombProblem(GOLOMB_MARK_NB)
        solver = solver_class(
            problem,
            log_level="ERROR",
            restart_policy=RestartPolicy(RESTART_LUBY, 2),
            neighborhood=RandomNeighborhood(range(problem.domain_nb), 20),
        )
        solution = solver.find_best(problem.length_idx, DOMAIN_MIN, mode)
        assert solution is not None
        assert solution[problem.length_idx] == GOLOMB_LENGTH
        assert not solver.interrupted
        assert solver.statistics[STATS_IDX_SOLVER_RESTART_NB] > 0

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    @pytest.mark.parametrize("mode", [OPTIM_PRUNE, OPTIM_RESET])
    def test_find_best_without_a_descent_with_no_fixing_proves_nothing(
        self, solver_class: type[BacktrackSolver | LcgSolver], mode: str
    ) -> None:
        # each neighborhood fixes all the variables but the length, which the bound excludes: only the timeout ends the
        # search; a solver that takes an exhausted neighborhood for a proof stops after the first one
        problem = GolombProblem(GOLOMB_MARK_NB)
        solver = solver_class(
            problem,
            log_level="ERROR",
            restart_policy=RestartPolicy(RESTART_CONSTANT, 2),
            neighborhood=RandomNeighborhood(range(problem.domain_nb), 100),
        )
        solution = solver.find_best(problem.length_idx, DOMAIN_MIN, mode, timeout=0.2)
        assert solution is not None
        assert solver.interrupted

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    def test_find_best_is_the_same_for_each_search(self, solver_class: type[BacktrackSolver | LcgSolver]) -> None:
        # each search starts the draws of the neighborhoods again: two searches of one solver find the same solutions
        problem = GolombProblem(GOLOMB_MARK_NB)
        solver = solver_class(
            problem,
            log_level="ERROR",
            restart_policy=RestartPolicy(RESTART_LUBY, 2),
            neighborhood=RandomNeighborhood(range(problem.domain_nb), 20, seed=3),
        )
        # the counters of the search, as the statistics array accumulates them over the searches of the solver
        counters = [STATS_IDX_SOLVER_RESTART_NB, STATS_IDX_SOLVER_CHOICE_NB, STATS_IDX_SOLVER_BACKTRACK_NB]
        totals = []
        for _ in range(2):
            solver.find_best(problem.length_idx, DOMAIN_MIN, OPTIM_PRUNE)
            totals.append(solver.statistics[counters].copy())
        assert totals[0][0] > 0
        assert np.array_equal(totals[1] - totals[0], totals[0])

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    def test_find_best_reset_fixes_a_neighborhood_at_each_solution(
        self, solver_class: type[BacktrackSolver | LcgSolver]
    ) -> None:
        # in OPTIM_RESET, a neighborhood is fixed after each solution, also with no restart; only the timeout ends the
        # search
        problem = GolombProblem(GOLOMB_MARK_NB)
        solver = solver_class(
            problem, log_level="ERROR", neighborhood=RandomNeighborhood(range(problem.domain_nb), 100)
        )
        assert solver.find_best(problem.length_idx, DOMAIN_MIN, OPTIM_RESET, timeout=0.2) is not None
        assert solver.interrupted

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    def test_solve_after_find_best_has_no_fixing(self, solver_class: type[BacktrackSolver | LcgSolver]) -> None:
        # the neighborhood acts only after a solution of the current optimization: an enumeration finds all the
        # solutions
        problem = QueensProblem(QUEENS_NB)
        solver = solver_class(
            problem,
            log_level="ERROR",
            restart_policy=RestartPolicy(RESTART_LUBY, 1),
            neighborhood=RandomNeighborhood(range(QUEENS_NB), 100),
        )
        solver.find_best(0, DOMAIN_MAX, OPTIM_PRUNE, timeout=0.1)
        assert len(solver.find_all()) == QUEENS_SOLUTION_NB
