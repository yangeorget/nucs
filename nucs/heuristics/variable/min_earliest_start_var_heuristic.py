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
def min_earliest_start_var_heuristic(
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
    Chooses the unbound task with the smallest earliest start, the rule of the Set Times search.

    Each decision variable is the start of a task, so its min is the earliest start and its max the latest start. Ties
    go to the smallest latest start. With ``min_value``, whose two branches schedule the task at its earliest start or
    postpone it, this is the Set Times scheme.

    :param decision_variables: the decision variables, the start times of the tasks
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

    :return: the variable, or -1 when every task is bound
    :rtype: int
    """
    best_variable = -1
    best_earliest_start = sys.maxsize
    best_latest_start = sys.maxsize
    for variable in decision_variables:
        earliest_start = domains[variable, DOMAIN_MIN]
        latest_start = domains[variable, DOMAIN_MAX]
        # unbound, and better on (earliest_start, latest_start)
        if earliest_start < latest_start and (
            earliest_start < best_earliest_start
            or (earliest_start == best_earliest_start and latest_start < best_latest_start)
        ):
            best_earliest_start = earliest_start
            best_latest_start = latest_start
            best_variable = variable
    return best_variable
