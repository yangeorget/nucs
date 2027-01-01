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
from functools import partial

import numpy as np
import pytest
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import (
    DECISION_LE,
    DOMAIN_MAX,
    DOMAIN_MIN,
    EVENT_MASK_MIN_MAX,
    LOG_LEVEL_ERROR,
    PROP_CONSISTENCY,
    PROP_INCONSISTENCY,
)
from nucs.heuristics.heuristics import (
    VAR_HEURISTIC_CRITICAL_RESOURCE,
    register_dom_heuristic,
    register_var_heuristic,
)
from nucs.numba_helper import njit_no_refcount
from nucs.problems.problem import Problem
from nucs.propagators.explanations import explain_naive
from nucs.propagators.propagators import (
    ALG_ALLDIFFERENT,
    ALG_LEQ_C,
    ALG_SUM_EQ_C,
    get_complexity_linear,
    register_propagator,
)
from nucs.solvers.backtrack.backtrack_solver import BacktrackSolver
from nucs.solvers.backtrack.consistency_algorithms import register_consistency_algorithm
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
# the parameter of the propagator below that tells which of its functions raises
RAISE_NEVER = 0
RAISE_COMPUTE_DOMAINS = 1
RAISE_GET_TRIGGERS = 2
RAISE_EXPLAIN = 3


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

    @pytest.mark.parametrize(
        "solver_class,parameter,solution_nb",
        [
            # the solutions that the search finds before the exception stay
            (BacktrackSolver, RAISE_COMPUTE_DOMAINS, 2),
            (LcgSolver, RAISE_COMPUTE_DOMAINS, 2),
            (BacktrackSolver, RAISE_GET_TRIGGERS, 0),
            (LcgSolver, RAISE_GET_TRIGGERS, 0),
            (LcgSolver, RAISE_EXPLAIN, 2),
        ],
    )
    def test_an_exception_in_a_propagator_is_an_error(
        self, solver_class: type[TreeSearchSolver], parameter: int, solution_nb: int
    ) -> None:
        """
        With the JIT, the exception was printed and the function returned 0 to the search: a failure, no trigger or an
        empty explanation. The search continued and gave wrong answers.
        """
        solutions: list[NDArray] = []
        with pytest.raises(ValueError, match="raised by the test"):
            solver_class(raising_problem(parameter), log_level=LOG_LEVEL_ERROR).solve_all(solutions.append)
        assert len(solutions) == solution_nb

    def test_an_exception_in_a_heuristic_or_a_consistency_algorithm_is_an_error(self) -> None:
        var_heuristic = register_var_heuristic(raising_var_heuristic, "RAISING")
        dom_heuristic = register_dom_heuristic(raising_dom_heuristic, "RAISING")
        consistency_algorithm = register_consistency_algorithm(raising_consistency_algorithm, "RAISING")
        for new_solver in [
            partial(BacktrackSolver, consistency_algorithm=consistency_algorithm),
            *(
                partial(solver_class, searches=[search])
                for solver_class in SOLVER_CLASSES
                for search in (Search(var_heuristic=var_heuristic), Search(dom_heuristic=dom_heuristic))
            ),
        ]:
            with pytest.raises(ValueError, match="raised by the test"):
                new_solver(raising_problem(RAISE_NEVER), log_level=LOG_LEVEL_ERROR).find_all()

    @pytest.mark.parametrize(
        "solver_class,parameter",
        [
            (BacktrackSolver, RAISE_COMPUTE_DOMAINS),
            (LcgSolver, RAISE_COMPUTE_DOMAINS),
            # the exception leaves the analysis of a conflict in the middle
            (LcgSolver, RAISE_EXPLAIN),
        ],
    )
    def test_a_solver_can_search_again_after_an_exception(
        self, solver_class: type[TreeSearchSolver], parameter: int
    ) -> None:
        solver = solver_class(raising_problem(parameter), log_level=LOG_LEVEL_ERROR)
        with pytest.raises(ValueError, match="raised by the test"):
            solver.find_all()
        solver.problem.propagator_parameters[:] = RAISE_NEVER
        solutions = {tuple(solution.tolist()) for solution in solver.find_all()}
        assert solutions == {(0, 1, 2), (0, 2, 1), (3, 1, 2), (3, 2, 1)}


@njit_no_refcount
def compute_domains_raising(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements x != y on the bounds.
    """
    if parameters[0] == RAISE_COMPUTE_DOMAINS and domains[0, DOMAIN_MIN] == domains[0, DOMAIN_MAX] == 3:
        raise ValueError("raised by the test")
    for i in range(2):
        if domains[i, DOMAIN_MIN] == domains[i, DOMAIN_MAX]:
            value = domains[i, DOMAIN_MIN]
            if domains[1 - i, DOMAIN_MIN] == value:
                domains[1 - i, DOMAIN_MIN] += 1
            if domains[1 - i, DOMAIN_MAX] == value:
                domains[1 - i, DOMAIN_MAX] -= 1
            if domains[1 - i, DOMAIN_MIN] > domains[1 - i, DOMAIN_MAX]:
                return PROP_INCONSISTENCY
    return PROP_CONSISTENCY


@njit(cache=True)
def get_triggers_raising(n: int, variable: int, parameters: NDArray) -> int:
    if parameters[0] == RAISE_GET_TRIGGERS:
        raise ValueError("raised by the test")
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def explain_raising(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    # not for a failure, the first step of an analysis: the marks of the analysis are not empty here
    if parameters[0] == RAISE_EXPLAIN and var_idx >= 0:
        raise ValueError("raised by the test")
    return explain_naive(domains, parameters, var_idx, side, value, out)


@njit(cache=True)
def raising_var_heuristic(
    decision_variables: NDArray,
    domains: NDArray,
    entailed: NDArray,
    offsets: NDArray,
    propagator_variables: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_weights: NDArray,
    variable_activity: NDArray,
    params: NDArray,
) -> int:
    if len(domains) > 0:
        raise ValueError("raised by the test")
    return -1


@njit(cache=True)
def raising_dom_heuristic(domains: NDArray, variable: int, saved_values: NDArray, params: NDArray) -> tuple[int, int]:
    if len(domains) > 0:
        raise ValueError("raised by the test")
    return DECISION_LE, domains[variable, DOMAIN_MIN]


@njit(cache=True)
def raising_consistency_algorithm(
    statistics: NDArray,
    propagator_weights: NDArray,
    algorithm_flags: NDArray,
    propagator_infos: NDArray,
    offsets: NDArray,
    propagator_variables: NDArray,
    propagator_parameters: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    state: NDArray,
    domains: NDArray,
    entailed: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_indices: NDArray,
    choicepoints: NDArray,
    choicepoint_top: NDArray,
    triggered_propagators: NDArray,
    compute_domains_addrs: NDArray,
    domain_buffer: NDArray,
) -> int:
    if len(domains) > 0:
        raise ValueError("raised by the test")
    return 0


def raising_problem(parameter: int) -> Problem:
    """
    Returns a problem with three different variables, whose propagator raises.

    The values 0 and 3 of the first variable give two solutions each, and the values 1 and 2 give a conflict. So the
    search finds two solutions, then explains a conflict, then comes to the 3 that compute_domains_raising refuses.

    :param parameter: the function of the propagator that raises, see RAISE_*
    :type parameter: int

    :return: the problem
    :rtype: Problem
    """
    algorithm = register_propagator(
        get_triggers_raising,
        get_complexity_linear,
        compute_domains_raising,
        idempotent=False,
        explain_fct=explain_raising,
    )
    problem = Problem([(0, 3), (1, 2), (1, 2)])
    for variables in ([0, 1], [0, 2], [1, 2]):
        problem.add_propagator(algorithm, variables, [parameter])
    return problem
