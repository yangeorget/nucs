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

from nucs.constants import (
    DOMAIN_MAX,
    DOMAIN_MIN,
    EVENT_MASK_MIN_MAX,
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.propagators.max_eq_propagator import extremum_bound


def get_complexity_arg_max(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: the time complexity of the propagator
    :rtype: int
    """
    return n


@njit(cache=True)
def get_triggers_arg_max(n: int, variable: int, parameters: NDArray) -> int:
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
def compute_domains_arg_max(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`x_{n} = o + \\min \\{ i \\mid x_i = \\max_j x_j \\}`: x_n is the index of the first maximum
    of the x_i, where o is the index of x_0.

    :param domains: the domains of the variables: the x_i, then the index
    :type domains: NDArray
    :param parameters: the parameters: o, the index of x_0
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    return compute_domains_arg_extremum(domains, parameters, True)


@njit(cache=True, inline="always")
def narrow_extremum_bound(domains: NDArray, is_max: bool, i: int, side: int, value: int) -> bool:
    """
    Narrows a bound of a variable, seen through the negation of all the values for arg_min, so that arg_min reads
    as arg_max.

    :param domains: the domains of the variables
    :type domains: NDArray
    :param is_max: True for arg_max, False for arg_min
    :type is_max: bool
    :param i: the variable
    :type i: int
    :param side: DOMAIN_MIN to raise the minimum, DOMAIN_MAX to lower the maximum, as seen by arg_max
    :type side: int
    :param value: the new bound, as seen by arg_max
    :type value: int

    :return: True when the bound changes
    :rtype: bool
    """
    if not is_max:
        side = DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN
        value = -value
    if side == DOMAIN_MIN:
        if domains[i, DOMAIN_MIN] < value:
            domains[i, DOMAIN_MIN] = value
            return True
    elif domains[i, DOMAIN_MAX] > value:
        domains[i, DOMAIN_MAX] = value
        return True
    return False


@njit(cache=True, inline="always")
def is_arg_extremum_candidate(domains: NDArray, is_max: bool, i: int, a: int, first: int) -> bool:
    """
    Tells whether x_i can be the first maximum, from the largest minimum a of the x_j and the first x_j with it.

    :param domains: the domains of the variables
    :type domains: NDArray
    :param is_max: True for arg_max, False for arg_min
    :type is_max: bool
    :param i: the index to examine
    :type i: int
    :param a: the largest minimum of the x_j, as seen by arg_max
    :type a: int
    :param first: the first j such that the minimum of x_j is a
    :type first: int

    :return: True when x_i can be the first maximum
    :rtype: bool
    """
    # x_i must reach x_first, and must be larger than it when first comes before i
    return extremum_bound(domains, is_max, i, DOMAIN_MAX) >= a + (1 if first < i else 0)


@njit(cache=True, inline="always")
def compute_domains_arg_extremum(domains: NDArray, parameters: NDArray, is_max: bool) -> int:
    """
    Filters the index of the first maximum (arg_max), or of the first minimum (arg_min) through the negation of all
    the values. The result is bounds consistent.

    One pass is idempotent. The caps do not change an index that can be the first maximum: such an x_i before the
    first candidate with u is already below u, and no candidate is above u. Thus the caps change only the x_j out of
    the index bounds. When the index is fixed, its minimum becomes the largest minimum, and the index stays a
    candidate.

    :param domains: the domains of the variables: the x_i, then the index
    :type domains: NDArray
    :param parameters: the parameters: the index of x_0
    :type parameters: NDArray
    :param is_max: True for arg_max, False for arg_min
    :type is_max: bool

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains) - 1
    offset = parameters[0]
    lo = max(int(domains[n, DOMAIN_MIN]) - offset, 0)
    hi = min(int(domains[n, DOMAIN_MAX]) - offset, n - 1)
    # the maximum is at least a, the largest minimum, and x_first is the first x_j with it
    a = extremum_bound(domains, is_max, 0, DOMAIN_MIN)
    first = 0
    for j in range(1, n):
        x_min = extremum_bound(domains, is_max, j, DOMAIN_MIN)
        if x_min > a:
            a = x_min
            first = j
    while lo <= hi and not is_arg_extremum_candidate(domains, is_max, lo, a, first):
        lo += 1
    while hi > lo and not is_arg_extremum_candidate(domains, is_max, hi, a, first):
        hi -= 1
    if lo > hi:
        return PROP_INCONSISTENCY
    domains[n, DOMAIN_MIN] = lo + offset
    domains[n, DOMAIN_MAX] = hi + offset
    # the maximum is at most u, and an x_j before the first candidate with u loses the tie with it
    u = extremum_bound(domains, is_max, lo, DOMAIN_MAX)
    first_u = lo
    for i in range(lo + 1, hi + 1):
        x_max = extremum_bound(domains, is_max, i, DOMAIN_MAX)
        if x_max > u:
            u = x_max
            first_u = i
    for j in range(n):
        if (
            narrow_extremum_bound(domains, is_max, j, DOMAIN_MAX, u - 1 if j < first_u else u)
            and domains[j, DOMAIN_MIN] > domains[j, DOMAIN_MAX]
        ):
            return PROP_INCONSISTENCY
    if lo < hi:
        return PROP_CONSISTENCY
    # a fixed index must reach x_first, and must be larger than it when first comes before the index
    if first != lo:
        # the candidate test makes sure that x_lo can reach this bound
        narrow_extremum_bound(domains, is_max, lo, DOMAIN_MIN, a + (1 if first < lo else 0))
    # entailed when each x_j before the index is below x_index, and each x_j after it is not above x_index
    x_min = extremum_bound(domains, is_max, lo, DOMAIN_MIN)
    for j in range(n):
        if j != lo and extremum_bound(domains, is_max, j, DOMAIN_MAX) >= x_min + (1 if j > lo else 0):
            return PROP_CONSISTENCY
    return PROP_ENTAILMENT
