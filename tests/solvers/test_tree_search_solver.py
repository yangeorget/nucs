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

from nucs.constants import DOMAIN_MAX, LOG_LEVEL_ERROR
from nucs.heuristics.heuristics import VAR_HEURISTIC_CRITICAL_RESOURCE
from nucs.problems.problem import Problem
from nucs.propagators.propagators import ALG_ALLDIFFERENT, ALG_LEQ_C, ALG_SUM_EQ_C
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.choicepoints import CHOICEPOINT_WIDTH
from nucs.solvers.lcg.lcg_solver import LcgSolver
from nucs.solvers.searches import Search
from nucs.solvers.solver import OPTIM_PRUNE, OPTIM_RESET
from nucs.solvers.state import TIGHTENING_UTRAIL_ENTRY_NB
from nucs.solvers.tree_search_solver import (
    STEP_TIGHTENING_NB,
    TreeSearchSolver,
    allocate_search_arrays,
    double_rows,
)

SOLVER_CLASSES = [BacktrackSolver, LcgSolver]
# the resource and the duration of two tasks: the heuristic ignores a task on a negative resource
SECOND_TASK_IGNORED = [[0, 1], [-1, 1]]


class TestTreeSearchSolver:
    def test_allocate_search_arrays_lays_out_the_state(self) -> None:
        """The domains and the entailment flags are views on the state, before the propagator state and the count."""
        problem = Problem([(0, 7), (0, 7), (0, 7)])
        problem.add_propagator(ALG_ALLDIFFERENT, range(3))
        problem.init()
        state, domains, entailed, utrail_headroom, _, utrail_top, utrail_indices, _, choicepoint_top = (
            allocate_search_arrays(problem)
        )
        assert len(state) == 2 * 3 + 1 + problem.state_width + 1
        domains[1, 1] = 5  # (variable 1, its max) is the cell (1 << 1) | 1
        assert state[3] == 5
        entailed[0] = 1  # the flag of propagator 0 follows the 2 * domain_nb bounds
        assert state[6] == 1
        assert len(utrail_indices) == len(state)
        assert utrail_headroom == (
            2 * 3 + 1 + problem.state_trailed_width + 1 + STEP_TIGHTENING_NB * TIGHTENING_UTRAIL_ENTRY_NB
        )
        assert utrail_top.tolist() == [0]
        assert choicepoint_top.tolist() == [1]

    @pytest.mark.parametrize(
        "domain_nb,utrail_sz,stack_height",
        [
            # a small problem gets the measured floors
            (2, 1 << 16, 1 << 13),
            # a wide problem gets the sizes derived from it: 16 x headroom and 4 x domain_nb
            (3000, 16 * (2 * 3000 + 1 + STEP_TIGHTENING_NB * TIGHTENING_UTRAIL_ENTRY_NB), 4 * 3000),
        ],
    )
    def test_allocate_search_arrays_sizes_the_undo_trail_and_the_stack(
        self, domain_nb: int, utrail_sz: int, stack_height: int
    ) -> None:
        problem = Problem([(0, 1)] * domain_nb)
        problem.init()
        _, _, _, _, utrail_log, _, _, choicepoints, _ = allocate_search_arrays(problem)
        assert utrail_log.shape == (utrail_sz, 2)
        assert choicepoints.shape == (stack_height, CHOICEPOINT_WIDTH)

    @pytest.mark.parametrize("width", [2, CHOICEPOINT_WIDTH])  # a row of the undo trail, a row of the stack
    def test_double_rows_keeps_the_rows(self, width: int) -> None:
        array = np.arange(3 * width, dtype=np.int32).reshape(3, width)
        grown = double_rows(array)
        assert grown.shape == (6, width)
        assert grown.dtype == np.int32
        assert grown[:3].tolist() == array.tolist()

    @pytest.mark.parametrize("solver_class", SOLVER_CLASSES)
    @pytest.mark.parametrize("mode", [OPTIM_PRUNE, OPTIM_RESET])
    @pytest.mark.parametrize(
        "search,message",
        [
            (Search([0]), "unbound variables 1: variables 1 are in no search"),
            (
                Search(var_heuristic=VAR_HEURISTIC_CRITICAL_RESOURCE, var_heuristic_params=SECOND_TASK_IGNORED),
                "unbound variables 1: the variable heuristics of their searches return -1",
            ),
        ],
    )
    def test_a_variable_that_no_search_chooses_is_an_error(
        self, solver_class: type[TreeSearchSolver], mode: str, search: Search, message: str
    ) -> None:
        # y <= x: x = 0 binds y, so the search finds this solution, and x = 1 leaves y unbound. A backtrack there gave 0
        # as the maximum of x, in place of 2
        problem = Problem([(0, 2), (0, 2)])
        problem.add_propagator(ALG_LEQ_C, [1, 0], [0])
        solver = solver_class(problem, searches=[search], log_level=LOG_LEVEL_ERROR)
        solutions = solver.optimize(0, DOMAIN_MAX, mode)
        assert next(solutions).tolist() == [0, 0]
        with pytest.raises(ValueError, match=message):
            next(solutions)
        # a last search that chooses the variable gives the optimum
        solver = solver_class(problem, searches=[search, Search()], log_level=LOG_LEVEL_ERROR)
        optimum = solver.find_best(0, DOMAIN_MAX, mode)
        assert optimum is not None and optimum[0] == 2
        assert len(solver.find_all()) == 6

    @pytest.mark.parametrize("solver_class", SOLVER_CLASSES)
    def test_a_search_can_leave_out_a_variable_that_the_propagation_binds(
        self, solver_class: type[TreeSearchSolver]
    ) -> None:
        problem = Problem([(0, 1)] * 2)
        problem.add_propagator(ALG_SUM_EQ_C, [0, 1], [1])
        solver = solver_class(problem, searches=[Search([0])], log_level=LOG_LEVEL_ERROR)
        assert sorted(solution.tolist() for solution in solver.find_all()) == [[0, 1], [1, 0]]
