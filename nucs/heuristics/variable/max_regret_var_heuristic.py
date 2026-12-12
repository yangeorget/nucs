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
import sys

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN


@njit(cache=True)
def max_regret_var_heuristic(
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
    Chooses the variable with the maximal regret (difference between the best and second-best value).

    :param decision_variables: the decision variables
    :type decision_variables: NDArray
    :param domains: the domains
    :type domains: NDArray
    :param entailed: whether each propagator is entailed, unused here
    :type entailed: NDArray
    :param offsets: the offsets of the propagators, unused here
    :type offsets: NDArray
    :param propagator_variables: the variables of the propagators, unused here
    :type propagator_variables: NDArray
    :param triggers: the propagators to wake, grouped by variable and event, unused here
    :type triggers: NDArray
    :param triggers_offsets: the offsets of each (variable, event) slice of triggers, unused here
    :type triggers_offsets: NDArray
    :param propagator_weights: the failure weights of the propagators, unused here
    :type propagator_weights: NDArray
    :param variable_activity: the activity of each variable, followed by the increment and its growth, unused here
    :type variable_activity: NDArray
    :param params: a two-dimensional (first dimension corresponds to variables, second to values) costs array
    :type params: NDArray

    :return: the variable
    :rtype: int
    """
    best_score = best_variable = -1
    for variable in decision_variables:
        domain = domains[variable]
        if domain[DOMAIN_MIN] < domain[DOMAIN_MAX]:
            score = regret(domain, params[variable])
            if best_score < score:
                best_variable = variable
                best_score = score
    return best_variable


@njit(cache=True)
def regret(domain: NDArray, costs: NDArray) -> int:
    best_cost = second_cost = sys.maxsize
    for value in range(domain[DOMAIN_MIN], domain[DOMAIN_MAX] + 1):
        cost = costs[value]
        if 0 < cost < best_cost:
            second_cost = best_cost
            best_cost = cost
        elif 0 < cost < second_cost:
            second_cost = cost
    return second_cost - best_cost
