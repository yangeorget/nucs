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
"""
The steps of one node of the search, which the two search loops share.

The steps are the search policy: when the search stops, the variable to branch on, and what it records after a failure
and a decision. The loops differ only in how they decide, propagate and backtrack.

Each step is inlined, so that each loop compiles as one function.
"""

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.heuristics.heuristics import TYPE_VAR_HEURISTIC
from nucs.numba_helper import function_at
from nucs.solvers.interrupter import INTERRUPTION_DEADLINE, INTERRUPTION_EXTERNAL
from nucs.solvers.live_lists import (
    LIVE_LIST_END,
    LIVE_LIST_SEARCH,
    LIVE_LIST_START,
    live_lists_pop,
    live_lists_update,
)
from nucs.solvers.state import unbound_index
from nucs.solvers.tree_search_solver import (
    SEARCH_CONTROL_CONFLICT_VARIABLE,
    SEARCH_CONTROL_DECISION_VARIABLE,
    SEARCH_CONTROL_FAILURE_NB,
    SEARCH_CONTROL_LAST_CONFLICT,
    SEARCH_CONTROL_LEVEL,
    SEARCH_CONTROL_LIVE_LIST_NB,
    SEARCH_CONTROL_LIVE_SEARCH_NB,
    SEARCH_CONTROL_RESTART_LIMIT,
    SOLVER_CHOICEPOINTS_FULL,
    SOLVER_INTERRUPTED,
    SOLVER_RESTART,
    SOLVER_RUNNING,
    SOLVER_UTRAIL_FULL,
)
from nucs.statistics import STATS_IDX_SOLVER_CHOICE_DEPTH, STATS_IDX_SOLVER_CHOICE_NB


@njit(cache=True, inline="always")
def stop_status(
    interruption: NDArray,
    search_control: NDArray,
    utrail_log: NDArray,
    utrail_top: NDArray,
    utrail_headroom: int,
    choicepoint_top: NDArray,
    max_choicepoint: int,
) -> int:
    """
    Returns why the search must stop before the propagation of a node, or SOLVER_RUNNING.

    An interruption first, then the restart limit, so that the solver never restarts from a half-done state, then the
    room of the arrays: the search stops for the solver to grow an array, because with boundscheck off it would write
    past it.

    :param interruption: the cells of the interrupter, see INTERRUPTION_*
    :type interruption: NDArray
    :param search_control: the control of the search, see SEARCH_CONTROL_*
    :type search_control: NDArray
    :param utrail_log: the undo log of (cell index, old value) pairs
    :type utrail_log: NDArray
    :param utrail_top: the undo trail size as a Numpy array
    :type utrail_top: NDArray
    :param utrail_headroom: the undo trail entries that one node can add at most
    :type utrail_headroom: int
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param max_choicepoint: the highest index of choice point at which a decision still fits in the stack
    :type max_choicepoint: int

    :return: SOLVER_INTERRUPTED, SOLVER_RESTART, SOLVER_UTRAIL_FULL, SOLVER_CHOICEPOINTS_FULL or SOLVER_RUNNING
    :rtype: int
    """
    if interruption[INTERRUPTION_EXTERNAL] | interruption[INTERRUPTION_DEADLINE]:
        return SOLVER_INTERRUPTED
    if 0 <= search_control[SEARCH_CONTROL_RESTART_LIMIT] <= search_control[SEARCH_CONTROL_FAILURE_NB]:
        return SOLVER_RESTART
    if utrail_top[0] + utrail_headroom > len(utrail_log):
        return SOLVER_UTRAIL_FULL
    if choicepoint_top[0] > max_choicepoint:
        return SOLVER_CHOICEPOINTS_FULL
    return SOLVER_RUNNING


@njit(cache=True, inline="always")
def select_variable(
    state: NDArray,
    domains: NDArray,
    entailed: NDArray,
    offsets: NDArray,
    propagator_variables: NDArray,
    triggers: NDArray,
    triggers_offsets: NDArray,
    propagator_weights: NDArray,
    variable_activity: NDArray,
    search_control: NDArray,
    variable_searches: NDArray,
    decision_variables: NDArray,
    decision_variables_offsets: NDArray,
    live_lists: NDArray,
    choicepoint_top: NDArray,
    var_heuristic_addrs: NDArray,
    var_heuristic_params: NDArray,
    var_heuristic_params_offsets: NDArray,
    var_heuristic_params_shapes: NDArray,
) -> tuple[int, int]:
    """
    Returns the variable to branch on, and the search that owns it.

    The searches are sequential: the first search with an unbound decision variable chooses with its own heuristic. With
    last-conflict (Lecoutre et al. 2009), the variable of the last refuted decision, while unbound, takes the decision
    of the search that owns it; the earlier searches have no unbound variable, so the order of the searches stays.

    A heuristic that ignores the bound variables gets a live list (nucs.solvers.live_lists), and its search is not
    called again below the node where all its variables are bound.

    :param state: the state of the search, whose last cell is the number of unbound variables
    :type state: NDArray
    :param domains: the domains of the variables
    :type domains: NDArray
    :param entailed: the entailment flags of the propagators
    :type entailed: NDArray
    :param offsets: the offsets of the variables in the problem
    :type offsets: NDArray
    :param propagator_variables: the variables of the propagators
    :type propagator_variables: NDArray
    :param triggers: the propagators that the events on each variable trigger
    :type triggers: NDArray
    :param triggers_offsets: the offsets of the triggers
    :type triggers_offsets: NDArray
    :param propagator_weights: the weights of the propagators (see nucs.solvers.weights)
    :type propagator_weights: NDArray
    :param variable_activity: the activity of each variable (see nucs.solvers.weights)
    :type variable_activity: NDArray
    :param search_control: the control of the search, see SEARCH_CONTROL_*
    :type search_control: NDArray
    :param variable_searches: the search that owns each variable
    :type variable_searches: NDArray
    :param decision_variables: the decision variables of all the searches, one after the other
    :type decision_variables: NDArray
    :param decision_variables_offsets: the offsets of the decision variables of each search
    :type decision_variables_offsets: NDArray
    :param live_lists: the rows of the live lists
    :type live_lists: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    :param var_heuristic_addrs: the compiled address of the variable heuristic of each search
    :type var_heuristic_addrs: NDArray
    :param var_heuristic_params: the parameters of the variable heuristics, one after the other
    :type var_heuristic_params: NDArray
    :param var_heuristic_params_offsets: the offsets of the parameters of each variable heuristic
    :type var_heuristic_params_offsets: NDArray
    :param var_heuristic_params_shapes: the shape of the parameters of each variable heuristic
    :type var_heuristic_params_shapes: NDArray

    :return: the search that owns the decision, and the variable, -1 when no search chooses one: a variable is unbound at
             this node, so the loop must not take this for a failure
    :rtype: Tuple[int, int]
    """
    level = choicepoint_top[0]
    live_list_nb = live_lists_pop(
        live_lists, search_control[SEARCH_CONTROL_LIVE_LIST_NB], search_control[SEARCH_CONTROL_LEVEL]
    )
    search_control[SEARCH_CONTROL_LEVEL] = level
    # the earlier searches have no unbound variable
    first_search_idx = live_lists[live_list_nb - 1, LIVE_LIST_SEARCH] if live_list_nb > 0 else 0
    search_idx = 0
    variable = -1
    conflict_variable = search_control[SEARCH_CONTROL_CONFLICT_VARIABLE]
    for search_idx in range(first_search_idx, len(decision_variables_offsets) - 1):
        if (
            conflict_variable >= 0
            and variable_searches[conflict_variable] == search_idx
            and domains[conflict_variable, DOMAIN_MIN] < domains[conflict_variable, DOMAIN_MAX]
        ):
            variable = conflict_variable
        else:
            start = decision_variables_offsets[search_idx]
            end = decision_variables_offsets[search_idx + 1]
            if search_idx < search_control[SEARCH_CONTROL_LIVE_SEARCH_NB]:
                live_list_nb = live_lists_update(
                    domains,
                    decision_variables,
                    decision_variables_offsets,
                    live_lists,
                    live_list_nb,
                    level,
                    search_idx,
                    state[unbound_index(state)],
                )
                start = live_lists[live_list_nb - 1, LIVE_LIST_START]
                end = live_lists[live_list_nb - 1, LIVE_LIST_END]
            variable = function_at(var_heuristic_addrs, search_idx, TYPE_VAR_HEURISTIC)(
                decision_variables[start:end],
                domains,
                entailed,
                offsets,
                propagator_variables,
                triggers,
                triggers_offsets,
                propagator_weights,
                variable_activity,
                var_heuristic_params[
                    var_heuristic_params_offsets[search_idx] : var_heuristic_params_offsets[search_idx + 1]
                ].reshape(var_heuristic_params_shapes[search_idx, 0], var_heuristic_params_shapes[search_idx, 1]),
            )
        if variable != -1:
            break
    search_control[SEARCH_CONTROL_LIVE_LIST_NB] = live_list_nb
    return search_idx, variable


@njit(cache=True, inline="always")
def record_level(search_control: NDArray, choicepoint_top: NDArray) -> None:
    """
    Keeps the lowest level since the last choice, for the live lists. Each node calls it, before its choice.

    :param search_control: the control of the search, see SEARCH_CONTROL_*
    :type search_control: NDArray
    :param choicepoint_top: the index of the top of the choice points as a Numpy array
    :type choicepoint_top: NDArray
    """
    search_control[SEARCH_CONTROL_LEVEL] = min(search_control[SEARCH_CONTROL_LEVEL], np.int64(choicepoint_top[0]))


@njit(cache=True, inline="always")
def record_failure(search_control: NDArray) -> None:
    """
    Counts a failure, and makes the variable of the last decision the conflict variable.

    A failure after a refutation keeps the conflict variable: after x fails on all its values, the search refutes an
    earlier decision on y, and must then try x first.

    :param search_control: the control of the search, see SEARCH_CONTROL_*
    :type search_control: NDArray
    """
    search_control[SEARCH_CONTROL_FAILURE_NB] += 1
    if search_control[SEARCH_CONTROL_DECISION_VARIABLE] >= 0:
        search_control[SEARCH_CONTROL_CONFLICT_VARIABLE] = search_control[SEARCH_CONTROL_DECISION_VARIABLE]
        search_control[SEARCH_CONTROL_DECISION_VARIABLE] = -1


@njit(cache=True, inline="always")
def record_decision(statistics: NDArray, search_control: NDArray, variable: int, choicepoint: int) -> None:
    """
    Counts a decision, keeps its variable for last-conflict, and keeps the depth of the search.

    :param statistics: the statistics array
    :type statistics: NDArray
    :param search_control: the control of the search, see SEARCH_CONTROL_*
    :type search_control: NDArray
    :param variable: the variable of the decision
    :type variable: int
    :param choicepoint: the index of the top of the choice points after the decision
    :type choicepoint: int
    """
    statistics[STATS_IDX_SOLVER_CHOICE_NB] += 1
    if search_control[SEARCH_CONTROL_LAST_CONFLICT]:
        search_control[SEARCH_CONTROL_DECISION_VARIABLE] = variable
    statistics[STATS_IDX_SOLVER_CHOICE_DEPTH] = max(statistics[STATS_IDX_SOLVER_CHOICE_DEPTH], choicepoint)
