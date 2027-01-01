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
import sys

import numpy as np
from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN


@njit(cache=True)
def critical_resource_var_heuristic(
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
    Chooses a task for disjunctive scheduling problems such as the job-shop.

    Each decision variable is the start of a task; ``params[v]`` holds its ``(resource, duration)``. The search stays on
    one critical resource until its tasks are ordered, so that the disjunctive propagator can sequence it.

    The critical resource has an unbound task and the smallest slack ``max(lct) - min(est) - load``, then the tightest
    start window. In it, the task with the smallest window, then the smallest earliest start, is chosen, to be split
    low. A task on a negative resource is never chosen: another search must choose it.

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
    :param params: a two-dimensional array, ``params[v]`` is ``(resource, duration)`` of task ``v``
    :type params: NDArray

    :return: the variable, or -1 when every resource is sequenced (all the start times of its tasks bound)
    :rtype: int
    """
    inf = sys.maxsize
    resource_nb = 0
    for variable in decision_variables:
        resource = params[variable, 0]
        if resource >= resource_nb:
            resource_nb = resource + 1
    if resource_nb <= 0:
        return -1
    est_min = np.full(resource_nb, inf, dtype=np.int64)
    lct_max = np.full(resource_nb, -inf, dtype=np.int64)
    load = np.zeros(resource_nb, dtype=np.int64)
    tightest = np.full(resource_nb, inf, dtype=np.int64)  # the smallest unbound start window, inf when none
    for variable in decision_variables:
        resource = params[variable, 0]
        if resource < 0:
            continue
        lo = domains[variable, DOMAIN_MIN]
        hi = domains[variable, DOMAIN_MAX]
        duration = params[variable, 1]
        est_min[resource] = min(est_min[resource], lo)
        completion = hi + duration
        lct_max[resource] = max(lct_max[resource], completion)
        load[resource] += duration
        if lo < hi and hi - lo < tightest[resource]:
            tightest[resource] = hi - lo
    # the critical resource: the smallest slack among the resources with an unbound task
    critical = -1
    best_slack = inf
    best_tightest = inf
    for resource in range(resource_nb):
        if tightest[resource] < inf:
            slack = lct_max[resource] - est_min[resource] - load[resource]
            if slack < best_slack or (slack == best_slack and tightest[resource] < best_tightest):
                best_slack = slack
                best_tightest = tightest[resource]
                critical = resource
    if critical == -1:
        return -1
    best_variable = -1
    best_width = inf
    best_est = inf
    for variable in decision_variables:
        if params[variable, 0] != critical:
            continue
        lo = domains[variable, DOMAIN_MIN]
        hi = domains[variable, DOMAIN_MAX]
        if lo < hi:
            width = hi - lo
            if width < best_width or (width == best_width and lo < best_est):
                best_width = width
                best_est = lo
                best_variable = variable
    return best_variable
