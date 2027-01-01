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
import random
from itertools import islice

import numpy as np
import pytest

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, LOG_LEVEL_ERROR
from nucs.examples.golomb.golomb_problem import GolombProblem
from nucs.heuristics.heuristics import (
    DOM_HEURISTIC_MAX_VALUE,
    VAR_HEURISTIC_CRITICAL_RESOURCE,
    VAR_HEURISTIC_FIRST_NOT_INSTANTIATED,
    VAR_HEURISTIC_SMALLEST_DOMAIN,
)
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_NEQ
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.live_lists import (
    LIVE_LIST_END,
    LIVE_LIST_LEVEL,
    LIVE_LIST_MIN_LENGTH,
    LIVE_LIST_SEARCH,
    LIVE_LIST_START,
    LIVE_LIST_WIDTH,
    live_lists_create,
    live_lists_pop,
    live_lists_update,
)
from nucs.solvers.restart_policies import RESTART_LUBY, RestartPolicy
from nucs.solvers.searches import Search
from nucs.solvers.solver import OPTIM_PRUNE, OPTIM_RESET
from nucs.solvers.tree_search_solver import SEARCH_CONTROL_LIVE_LIST_NB, SEARCH_CONTROL_LIVE_SEARCH_NB
from nucs.statistics import STATS_IDX_SOLVER_ELAPSED_TIME


class TestLiveLists:
    def test_live_lists_create(self) -> None:
        decision_variables, live_lists = live_lists_create(
            np.array([4, 2, 7, 1, 0], dtype=np.uint32), np.array([0, 4, 5, 5], dtype=np.int64), 10
        )
        assert decision_variables.tolist() == [4, 2, 7, 1, 0, 0, 0, 0, 0, 0]
        assert live_lists.shape == (2 * 3 + 10, LIVE_LIST_WIDTH)

    @pytest.mark.parametrize("level,expected", [(9, 3), (5, 3), (4, 2), (2, 2), (1, 0), (0, 0)])
    def test_live_lists_pop(self, level: int, expected: int) -> None:
        live_lists = np.zeros((4, LIVE_LIST_WIDTH), dtype=np.int64)
        live_lists[:3, LIVE_LIST_LEVEL] = [2, 2, 5]
        assert live_lists_pop(live_lists, 3, level) == expected

    def test_live_lists_update_along_random_descents(self) -> None:
        """
        A list has all the unbound variables of its search, in the order of the search, and less than half of its
        variables are bound, also after a backtrack.
        """
        rng = random.Random(20261226)
        first, second = rng.sample(range(100), 60), rng.sample(range(100, 180), 40)
        offsets = np.array([0, 60, 100], dtype=np.int64)
        decision_variables, live_lists = live_lists_create(np.array(first + second, dtype=np.uint32), offsets, 200)
        for _ in range(20):
            domains = np.array([(0, 1)] * 200, dtype=np.int32)
            saved, live_list_nb = [domains.copy()], 0
            for _ in range(150):
                level = len(saved) - 1
                unbound = domains[:, DOMAIN_MIN] < domains[:, DOMAIN_MAX]
                search_idx = 0 if unbound[first].any() else 1
                live_list_nb = live_lists_update(
                    domains,
                    decision_variables,
                    offsets,
                    live_lists,
                    live_list_nb,
                    level,
                    search_idx,
                    int(unbound.sum()),
                )
                assert live_lists[live_list_nb - 1, LIVE_LIST_SEARCH] == search_idx
                start, end = live_lists[live_list_nb - 1, [LIVE_LIST_START, LIVE_LIST_END]]
                live_list = decision_variables[start:end].tolist()
                variables = second if search_idx else first
                expected = [variable for variable in variables if unbound[variable]]
                assert [variable for variable in live_list if unbound[variable]] == expected
                assert len(live_list) < LIVE_LIST_MIN_LENGTH or len(expected) > len(live_list) // 2
                assert live_list_nb <= len(live_lists)
                assert decision_variables[:100].tolist() == first + second  # the lists never write on the searches
                if rng.random() < 0.15 and level > 0 or not unbound[second].any():
                    del saved[rng.randrange(level) + 1 :]  # back to a level, whose choice then binds other variables
                    live_list_nb = live_lists_pop(live_lists, live_list_nb, len(saved) - 1)
                    domains[:] = saved[-1]
                else:
                    saved[-1] = domains.copy()
                    domains[rng.sample(range(200), rng.choice([1, 5, 50]))] = 1
                    saved.append(domains.copy())

    def test_live_lists_update_has_a_row_for_each_look(self) -> None:
        # the search has 16 variables and 9 are unbound: it looks at its list again each time that a variable is bound
        domain_nb = 40
        domains = np.array([(0, 1)] * domain_nb, dtype=np.int32)
        domains[:7] = 1
        offsets = np.array([0, 16], dtype=np.int64)
        decision_variables, live_lists = live_lists_create(np.arange(16, dtype=np.uint32), offsets, domain_nb)
        live_list_nb = 0
        for level, variable in enumerate(range(16, domain_nb)):
            live_list_nb = live_lists_update(
                domains, decision_variables, offsets, live_lists, live_list_nb, level, 0, domain_nb - 7 - level
            )
            assert live_list_nb == level + 2
            domains[variable] = 1
        assert live_list_nb <= len(live_lists)

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    @pytest.mark.parametrize("last_conflict", [False, True])
    @pytest.mark.parametrize("restarts", [False, True])
    def test_the_live_lists_do_not_change_the_search(
        self, solver_class: type, last_conflict: bool, restarts: bool
    ) -> None:
        # a coloring of a random graph with 3 colors: easy, but its first solutions need backtracks at all the levels
        n = 4 * LIVE_LIST_MIN_LENGTH
        rng = random.Random(1)
        edges = [rng.sample(range(n), 2) for _ in range(2 * n)]

        def solve(live: bool) -> tuple[list[list[int]], list[int]]:
            problem = Problem([(0, 2)] * n)
            for edge in edges:
                problem.add_propagator(ALG_NEQ, edge)
            solver = solver_class(
                problem,
                searches=[
                    Search(range(0, n, 2), VAR_HEURISTIC_SMALLEST_DOMAIN),
                    Search(range(1, n, 2), VAR_HEURISTIC_FIRST_NOT_INSTANTIATED, dom_heuristic=DOM_HEURISTIC_MAX_VALUE),
                ],
                restart_policy=RestartPolicy(RESTART_LUBY, 5) if restarts else RestartPolicy(),
                last_conflict=last_conflict,
                log_level=LOG_LEVEL_ERROR,
            )
            assert solver.search_control[SEARCH_CONTROL_LIVE_SEARCH_NB] == 2
            if not live:
                solver.search_control[SEARCH_CONTROL_LIVE_SEARCH_NB] = 0
            # the second solve starts again from the root
            solutions = [solution.tolist() for _ in range(2) for solution in islice(solver.solve(), 100)]
            assert (solver.search_control[SEARCH_CONTROL_LIVE_LIST_NB] > 2) == live
            solver.statistics[STATS_IDX_SOLVER_ELAPSED_TIME] = 0
            return solutions, solver.statistics.tolist()

        assert solve(True) == solve(False)

    @pytest.mark.parametrize("solver_class", [BacktrackSolver, LcgSolver])
    @pytest.mark.parametrize("mode", [OPTIM_PRUNE, OPTIM_RESET])
    def test_the_live_lists_do_not_change_an_optimization(self, solver_class: type, mode: str) -> None:
        def solve(live: bool) -> tuple[list[int], list[int]]:
            problem = GolombProblem(7)
            solver = solver_class(problem, log_level=LOG_LEVEL_ERROR)
            if not live:
                solver.search_control[SEARCH_CONTROL_LIVE_SEARCH_NB] = 0
            lengths = [int(s[problem.length_idx]) for s in solver.optimize(problem.length_idx, DOMAIN_MIN, mode)]
            solver.statistics[STATS_IDX_SOLVER_ELAPSED_TIME] = 0
            return lengths, solver.statistics.tolist()

        assert solve(True) == solve(False)

    @pytest.mark.parametrize(
        "var_heuristics,expected",
        [
            ([VAR_HEURISTIC_SMALLEST_DOMAIN, VAR_HEURISTIC_FIRST_NOT_INSTANTIATED], 2),
            # the search after a heuristic that reads the bound variables cannot say that this one is finished
            ([VAR_HEURISTIC_SMALLEST_DOMAIN, VAR_HEURISTIC_CRITICAL_RESOURCE, VAR_HEURISTIC_SMALLEST_DOMAIN], 1),
            ([VAR_HEURISTIC_CRITICAL_RESOURCE], 0),
        ],
    )
    def test_the_searches_that_use_the_live_lists(self, var_heuristics: list[int], expected: int) -> None:
        solver = BacktrackSolver(
            Problem([(0, 1)] * 3),
            # the parameters are for VAR_HEURISTIC_CRITICAL_RESOURCE: the resource and the duration of each task
            searches=[Search(var_heuristic=h, var_heuristic_params=[[0, 1]] * 3) for h in var_heuristics],
            log_level=LOG_LEVEL_ERROR,
        )
        assert solver.search_control[SEARCH_CONTROL_LIVE_SEARCH_NB] == expected
