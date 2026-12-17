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
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.propagators.propagators import watchers


@njit(cache=True)
def max_degree_var_heuristic(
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
    """
    Chooses the unbound variable with the largest degree (the FlatZinc selector occurrence, Gecode's
    INT_VAR_DEGREE_MAX).

    The degree of a variable is the number of the propagators that watch it (see watchers) and are not entailed. Thus
    it decreases during the search, as in Gecode, where an entailed propagator is removed. Ties go to the first
    variable in decision order.

    :param decision_variables: the decision variables
    :type decision_variables: NDArray
    :param domains: the domains
    :type domains: NDArray
    :param entailed: whether each propagator is entailed
    :type entailed: NDArray
    :param offsets: the offsets of the propagators, unused here
    :type offsets: NDArray
    :param propagator_variables: the variables of the propagators, unused here
    :type propagator_variables: NDArray
    :param triggers: the propagators to wake, grouped by variable and event
    :type triggers: NDArray
    :param triggers_offsets: the offsets of each (variable, event) slice of triggers
    :type triggers_offsets: NDArray
    :param propagator_weights: the failure weights of the propagators, unused here
    :type propagator_weights: NDArray
    :param variable_activity: the activity of each variable, followed by the increment and its growth, unused here
    :type variable_activity: NDArray
    :param params: a two-dimensional parameter array, unused here
    :type params: NDArray

    :return: the variable, or -1 when all the decision variables are bound
    :rtype: int
    """
    best_variable = -1
    best_degree = -1
    for variable in decision_variables:
        if domains[variable, DOMAIN_MIN] == domains[variable, DOMAIN_MAX]:
            continue
        variable_degree = degree(entailed, triggers, triggers_offsets, variable)
        if variable_degree > best_degree:
            best_variable = variable
            best_degree = variable_degree
    return best_variable


@njit(cache=True, inline="always")
def degree(entailed: NDArray, triggers: NDArray, triggers_offsets: NDArray, variable: int) -> int:
    """
    Returns the number of the propagators that watch a variable and are not entailed.

    :param entailed: whether each propagator is entailed
    :type entailed: NDArray
    :param triggers: the propagators to wake, grouped by variable and event
    :type triggers: NDArray
    :param triggers_offsets: the offsets of each (variable, event) slice of triggers
    :type triggers_offsets: NDArray
    :param variable: the variable
    :type variable: int

    :return: the degree of the variable
    :rtype: int
    """
    watchers_start, watchers_end = watchers(triggers_offsets, variable)
    count = 0
    for idx in range(watchers_start, watchers_end):
        if not entailed[triggers[idx]]:
            count += 1
    return count
