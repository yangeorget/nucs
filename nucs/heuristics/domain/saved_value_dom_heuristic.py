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

from nucs.constants import DECISION_EQ, DECISION_GT, DECISION_LE, DOMAIN_MAX, DOMAIN_MIN, SAVED_VALUE_NONE


@njit(cache=True)
def saved_value_dom_heuristic(
    domains: NDArray, variable: int, saved_values: NDArray, params: NDArray
) -> tuple[int, int]:
    """
    Chooses the saved value of the variable, or the bound nearest to it (phase saving, adapted to bounds).

    The saved value is the value in the last solution, or, in LcgSolver, when a backjump or a restart last unbound the
    variable (design/proposals/lcg.md, 6.2). Inside the domain, the decision is x = value; outside, x = the nearest
    bound. With no saved value, it splits the domain at its middle, lower half first.

    On the objective, this tries the smallest improvement first: after a solution v, the bound v - 1 is the nearest
    bound.

    :param domains: the domains
    :type domains: NDArray
    :param variable: the variable
    :type variable: int
    :param saved_values: the saved value of each variable, SAVED_VALUE_NONE when there is none
    :type saved_values: NDArray
    :param params: a two-dimensional parameter array, unused here
    :type params: NDArray

    :return: the kind of the decision and the value the domain is split at
    :rtype: Tuple[int, int]
    """
    value = saved_values[variable]
    if value == SAVED_VALUE_NONE:
        return DECISION_LE, (domains[variable, DOMAIN_MIN] + domains[variable, DOMAIN_MAX]) >> 1
    if value <= domains[variable, DOMAIN_MIN]:
        return DECISION_LE, domains[variable, DOMAIN_MIN]
    if value >= domains[variable, DOMAIN_MAX]:
        return DECISION_GT, domains[variable, DOMAIN_MAX] - 1
    return DECISION_EQ, value
