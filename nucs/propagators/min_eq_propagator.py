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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, EVENT_MASK_MIN_MAX, PROP_CONSISTENCY, PROP_INCONSISTENCY
from nucs.propagators.max_eq_propagator import explain_extremum


def get_complexity_min_eq(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return n


@njit(cache=True)
def get_triggers_min_eq(n: int, variable: int, parameters: NDArray) -> int:
    """
    Returns the triggers for this propagator.

    :param n: the number of variables
    :type n: int
    :param variable: the variable index
    :type variable: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an event mask
    :rtype: int
    """
    return EVENT_MASK_MIN_MAX


@njit(cache=True)
def compute_domains_min_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\min_i x_i = x_{n-1}`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: unused here
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    x = domains[:-1]
    y = domains[-1]
    n = len(x)
    # y = min_i x_i, so y is bounded by [min of the x mins, min of the x maxes]. A single manual
    # loop computes both reductions at once (replacing two np.min passes) and y's bounds are kept in
    # locals to avoid repeated array indexing.
    min_x_min = x[0, DOMAIN_MIN]
    min_x_max = x[0, DOMAIN_MAX]
    for i in range(1, n):
        min_x_min = min(min_x_min, x[i, DOMAIN_MIN])
        min_x_max = min(min_x_max, x[i, DOMAIN_MAX])
    y_min = y[DOMAIN_MIN]
    y_max = y[DOMAIN_MAX]
    if min_x_min > y_min:
        y_min = min_x_min
        y[DOMAIN_MIN] = y_min
    if min_x_max < y_max:
        y_max = min_x_max
        y[DOMAIN_MAX] = y_max
    if y_min > y_max:
        return PROP_INCONSISTENCY
    # No x_i may fall below y, so raise every x_i[DOMAIN_MIN] to y_min. The minimum y can take any value in
    # [y_min, y_max], so an x_i is a possible minimizer as soon as it can reach y_max; if a single
    # x_i can, it is the only one able to attain the minimum, hence it must be at most y_max.
    candidates_nb = 0
    candidate_idx = -1
    for i in range(n):
        x[i, DOMAIN_MIN] = max(x[i, DOMAIN_MIN], y_min)
        if x[i, DOMAIN_MIN] <= y_max:
            candidate_idx = i
            candidates_nb += 1
    if candidates_nb == 1:
        x[candidate_idx, DOMAIN_MAX] = y_max
    return PROP_CONSISTENCY


@njit(cache=True)
def explain_min_eq(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of y = min(x_i), as y = max(x_i) through the negation of all the values.

    :param domains: the bounds that the call read: the x_i, then y
    :type domains: NDArray
    :param parameters: unused
    :type parameters: NDArray
    :param var_idx: the variable of the literal, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [x >= value], DOMAIN_MAX for [x <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    return explain_extremum(domains, parameters, False, var_idx, side, value, out)
