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
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN
from nucs.heuristics.variable.max_degree_var_heuristic import degree


@njit(cache=True)
def smallest_domain_max_degree_var_heuristic(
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
    Chooses the unbound variable with the smallest domain, and on a tie the one with the largest degree (the FlatZinc
    selector most_constrained, Gecode's INT_VAR_SIZE_MIN with the tie-break INT_VAR_DEGREE_MAX).

    The degree is that of max_degree_var_heuristic: the number of the propagators that watch the variable and are not
    entailed. It is computed only for the variables whose domain is as small as the smallest so far. The ties that
    remain go to the first variable in decision order.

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
    best_size = np.int64(0)
    best_degree = -1
    for variable in decision_variables:
        size = np.int64(domains[variable, DOMAIN_MAX]) - np.int64(domains[variable, DOMAIN_MIN])
        if size == 0 or (best_variable != -1 and size > best_size):
            continue
        variable_degree = degree(entailed, triggers, triggers_offsets, variable)
        if best_variable == -1 or size < best_size or variable_degree > best_degree:
            best_variable = variable
            best_size = size
            best_degree = variable_degree
    return best_variable
