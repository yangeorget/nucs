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
from nucs.propagators.explanations import explain_naive, write_literal


def get_complexity_max_eq(n: int, parameters: NDArray) -> int:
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
def get_triggers_max_eq(n: int, variable: int, parameters: NDArray) -> int:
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
def compute_domains_max_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\max_i x_i = x_{n-1}`.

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
    # y = max_i x_i, so y is bounded by [max of the x mins, max of the x maxes]. A single manual
    # loop computes both reductions at once (replacing two np.max passes) and y's bounds are kept in
    # locals to avoid repeated array indexing.
    max_x_min = x[0, DOMAIN_MIN]
    max_x_max = x[0, DOMAIN_MAX]
    for i in range(1, n):
        max_x_min = max(max_x_min, x[i, DOMAIN_MIN])
        max_x_max = max(max_x_max, x[i, DOMAIN_MAX])
    y_min = y[DOMAIN_MIN]
    y_max = y[DOMAIN_MAX]
    if max_x_min > y_min:
        y_min = max_x_min
        y[DOMAIN_MIN] = y_min
    if max_x_max < y_max:
        y_max = max_x_max
        y[DOMAIN_MAX] = y_max
    if y_min > y_max:
        return PROP_INCONSISTENCY
    # No x_i may exceed y, so cap every x_i[DOMAIN_MAX] at y_max. The maximum y can take any value in
    # [y_min, y_max], so an x_i is a possible maximizer as soon as it can reach y_min; if a single
    # x_i can, it is the only one able to attain the maximum, hence it must be at least y_min.
    candidates_nb = 0
    candidate_idx = -1
    for i in range(n):
        x[i, DOMAIN_MAX] = min(x[i, DOMAIN_MAX], y_max)
        if x[i, DOMAIN_MAX] >= y_min:
            candidate_idx = i
            candidates_nb += 1
    if candidates_nb == 1:
        x[candidate_idx, DOMAIN_MIN] = y_min
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def extremum_bound(domains: NDArray, is_max: bool, i: int, side: int) -> int:
    """
    Returns a bound of a variable, seen through the negation of all the values for min_eq, so that min_eq reads as
    max_eq.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param is_max: True for max_eq, False for min_eq
    :type is_max: bool
    :param i: the variable
    :type i: int
    :param side: DOMAIN_MIN or DOMAIN_MAX, as seen by max_eq
    :type side: int

    :return: the bound
    :rtype: int
    """
    if is_max:
        return int(domains[i, side])
    return -int(domains[i, DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN])


@njit(cache=True, inline="always")
def write_extremum_literal(out: NDArray, row: int, is_max: bool, i: int, side: int, value: int) -> int:
    """
    Writes a literal that is seen through the negation of all the values for min_eq.

    :param out: the explanation
    :type out: NDArray
    :param row: the row to write
    :type row: int
    :param is_max: True for max_eq, False for min_eq
    :type is_max: bool
    :param i: the variable of the literal
    :type i: int
    :param side: DOMAIN_MIN or DOMAIN_MAX, as seen by max_eq
    :type side: int
    :param value: the value, as seen by max_eq
    :type value: int

    :return: the next row
    :rtype: int
    """
    if is_max:
        return write_literal(out, row, i, side, value)
    return write_literal(out, row, i, DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN, -value)


@njit(cache=True, inline="always")
def explain_extremum(
    domains: NDArray, parameters: NDArray, is_max: bool, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of y = max(x_i) (design/proposals/lcg.md, 5.3), or of y = min(x_i) through the
    negation of all the values, from the bounds that the call read:

    - [y >= w]: one x_k with [x_k >= w];
    - [y <= w]: [x_i <= w] for each i;
    - [x_i <= w], the cap of x_i by y: [y <= w];
    - [x_c >= w], the only x that can reach the minimum of y: [y >= v] and [x_i <= v - 1] for each other i, with the
      smallest v >= w that the bounds of the other x_i allow;
    - a failure: an x_k above y, [x_k >= y_max + 1] and [y <= y_max]; or all the x_i below y, [x_i <= y_min - 1] and
      [y >= y_min].

    When the bounds do not force the literal, the explanation falls back to the naive one.

    :param domains: the bounds that the call read: the x_i, then y
    :type domains: NDArray
    :param parameters: the parameters of the propagator, unused but by the naive explanation
    :type parameters: NDArray
    :param is_max: True for max_eq, False for min_eq
    :type is_max: bool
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
    y = len(domains) - 1
    # the literal, as seen by max_eq
    max_side = side if is_max else (DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN)
    max_value = value if is_max else -value
    row = 0
    if var_idx == y and max_side == DOMAIN_MIN:
        for k in range(y):
            if extremum_bound(domains, is_max, k, DOMAIN_MIN) >= max_value:
                return write_extremum_literal(out, 0, is_max, k, DOMAIN_MIN, max_value)
    elif var_idx == y:
        for i in range(y):
            if extremum_bound(domains, is_max, i, DOMAIN_MAX) > max_value:
                return explain_naive(domains, parameters, var_idx, side, value, out)
        for i in range(y):
            row = write_extremum_literal(out, row, is_max, i, DOMAIN_MAX, max_value)
        return row
    elif var_idx >= 0 and max_side == DOMAIN_MAX:
        if extremum_bound(domains, is_max, y, DOMAIN_MAX) <= max_value:
            return write_extremum_literal(out, 0, is_max, y, DOMAIN_MAX, max_value)
    elif var_idx >= 0:
        bound = max_value
        for i in range(y):
            if i != var_idx:
                bound = max(bound, extremum_bound(domains, is_max, i, DOMAIN_MAX) + 1)
        if extremum_bound(domains, is_max, y, DOMAIN_MIN) >= bound:
            row = write_extremum_literal(out, 0, is_max, y, DOMAIN_MIN, bound)
            for i in range(y):
                if i != var_idx:
                    row = write_extremum_literal(out, row, is_max, i, DOMAIN_MAX, bound - 1)
            return row
    else:
        y_min = extremum_bound(domains, is_max, y, DOMAIN_MIN)
        y_max = extremum_bound(domains, is_max, y, DOMAIN_MAX)
        for k in range(y):
            if extremum_bound(domains, is_max, k, DOMAIN_MIN) > y_max:
                row = write_extremum_literal(out, 0, is_max, k, DOMAIN_MIN, y_max + 1)
                return write_extremum_literal(out, row, is_max, y, DOMAIN_MAX, y_max)
        for i in range(y):
            if extremum_bound(domains, is_max, i, DOMAIN_MAX) >= y_min:
                return explain_naive(domains, parameters, var_idx, side, value, out)
        for i in range(y):
            row = write_extremum_literal(out, row, is_max, i, DOMAIN_MAX, y_min - 1)
        return write_extremum_literal(out, row, is_max, y, DOMAIN_MIN, y_min)
    return explain_naive(domains, parameters, var_idx, side, value, out)


@njit(cache=True)
def explain_max_eq(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of y = max(x_i).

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
    return explain_extremum(domains, parameters, True, var_idx, side, value, out)
