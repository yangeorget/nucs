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


@njit(cache=True)
def activity_var_heuristic(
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
    Chooses the unbound variable with the highest activity (VSIDS, Moskewicz et al. 2001, as in MiniSat and Chuffed).

    The conflict analysis of LcgSolver raises the activity of each variable that it marks, and the recent conflicts
    count more than the old ones (design/proposals/lcg.md, 6.1). Ties go to the smallest domain, then to the first
    variable in decision order. Nothing raises the activities under BacktrackSolver: they stay equal, and the heuristic
    then chooses as smallest_domain.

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
    :param variable_activity: the activity of each variable, followed by the increment and its growth
    :type variable_activity: NDArray
    :param params: a two-dimensional parameter array, unused here
    :type params: NDArray

    :return: the variable, or -1 when all the decision variables are bound
    :rtype: int
    """
    best_variable = -1
    best_activity = -np.inf
    best_size = np.int64(0)
    for variable in decision_variables:
        size = np.int64(domains[variable, DOMAIN_MAX]) - np.int64(domains[variable, DOMAIN_MIN])
        if size == 0:
            continue
        activity = variable_activity[variable]
        if activity > best_activity or (activity == best_activity and size < best_size):
            best_variable = variable
            best_activity = activity
            best_size = size
    return best_variable
