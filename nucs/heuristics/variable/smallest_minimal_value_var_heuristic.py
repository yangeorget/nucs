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
def smallest_minimal_value_var_heuristic(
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
    Chooses the first variable which is not instantiated with the smallest minimal value.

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
    :param params: a two-dimensional parameter array, unused here
    :type params: NDArray

    :return: the variable
    :rtype: int
    """
    best_min = sys.maxsize
    best_variable = -1
    for variable in decision_variables:
        domain = domains[variable]
        if domain[DOMAIN_MIN] < domain[DOMAIN_MAX] and domain[DOMAIN_MIN] < best_min:  # not instantiated
            best_variable = variable
            best_min = domain[DOMAIN_MIN]
    return best_variable
