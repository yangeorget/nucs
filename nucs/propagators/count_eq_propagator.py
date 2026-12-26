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

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY, STATE_REPORT
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.counts import (
    SCAN_DONE,
    STATE_LIVE,
    STATE_LIVE_SET_REPORT,
    exclude_value,
    exclude_value_live_set,
    force_value,
    force_value_live_set,
    scan_count,
    scan_count_live_set,
)
from nucs.propagators.explanations import explain_naive, write_literal


# inlined: a short constraint takes this path at each call
@njit(cache=True, inline="always")
def _compute_domains_count_eq_plain(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Scans all the variables: the plain path, for a propagator too narrow for a live set.

    Implements :math:`\\sum_i (x_i == a) = x_{n-1}`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: the parameters of the propagator, a is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first hint cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    a = int(parameters[0])
    x = domains[:-1]
    counter = domains[-1]
    counter_min = counter[DOMAIN_MIN]
    counter_max = counter[DOMAIN_MAX]
    count_min, count_max, stop = scan_count(x, a, counter_min, counter_max)
    if stop != SCAN_DONE:
        return PROP_INCONSISTENCY
    changed = False
    if count_min > counter_min:
        counter[DOMAIN_MIN] = count_min
        changed = True
    if count_max < counter_max:
        counter[DOMAIN_MAX] = count_max
        changed = True
    if count_min == count_max:
        return PROP_ENTAILMENT
    if count_min == counter_max:
        all_different, excluded = exclude_value(x, a)
        if all_different:
            return PROP_ENTAILMENT
        changed = changed or excluded
    if count_max == counter_min:
        force_value(x, a)
        return PROP_ENTAILMENT
    if not changed:
        prop_state[STATE_REPORT] = 0  # no write: the engine skips the scan
    return PROP_CONSISTENCY


@njit_no_refcount
def compute_domains_count_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`\\sum_i (x_i == a) = x_{n-1}`.

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: the parameters of the propagator, a is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first hint cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    if len(prop_state) < STATE_LIVE + len(domains):
        return _compute_domains_count_eq_plain(domains, parameters, prop_state)
    a = int(parameters[0])
    x = domains[:-1]
    counter = domains[-1]
    counter_min = counter[DOMAIN_MIN]
    counter_max = counter[DOMAIN_MAX]
    live_nb, count_min, count_max, stop = scan_count_live_set(x, prop_state, a, counter_min, counter_max)
    if stop != SCAN_DONE:
        return PROP_INCONSISTENCY
    changed = False
    if count_min > counter_min:
        counter[DOMAIN_MIN] = count_min
        changed = True
    if count_max < counter_max:
        counter[DOMAIN_MAX] = count_max
        changed = True
    if count_min == count_max:
        return PROP_ENTAILMENT
    if count_min == counter_max:
        all_different, excluded = exclude_value_live_set(x, prop_state, live_nb, a)
        if all_different:
            return PROP_ENTAILMENT
        changed = changed or excluded
    if count_max == counter_min:
        force_value_live_set(x, prop_state, live_nb, a)
        return PROP_ENTAILMENT
    if not changed:
        prop_state[STATE_LIVE_SET_REPORT] = 0  # no write: the engine skips the scan
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def write_count_eq_fixed(domains: NDArray, a: int, needed: int, row: int, out: NDArray) -> int:
    """
    Writes [x_k >= a] and [x_k <= a] for the first x_k fixed to a. The x_i of the literal is not fixed, so it is not one
    of them.

    :param domains: the bounds that the call read, the x_k then the counter
    :type domains: NDArray
    :param a: the counted value
    :type a: int
    :param needed: the number of x_k to write
    :type needed: int
    :param row: the next row of out
    :type row: int
    :param out: the explanation
    :type out: NDArray

    :return: the next row, -1 when fewer than needed x_k are fixed to a
    :rtype: int
    """
    for k in range(len(domains) - 1):
        if needed <= 0:
            break
        if domains[k, DOMAIN_MIN] == a and domains[k, DOMAIN_MAX] == a:
            row = write_literal(out, row, k, DOMAIN_MIN, a)
            row = write_literal(out, row, k, DOMAIN_MAX, a)
            needed -= 1
    return row if needed <= 0 else -1


@njit(cache=True, inline="always")
def write_count_eq_excluded(domains: NDArray, a: int, needed: int, row: int, out: NDArray) -> int:
    """
    Writes, for the first x_k whose bounds exclude a, the weakest bound that excludes it: [x_k >= a + 1] or [x_k <= a -
    1]. The x_i of the literal is not one of them.

    :param domains: the bounds that the call read, the x_k then the counter
    :type domains: NDArray
    :param a: the counted value
    :type a: int
    :param needed: the number of x_k to write
    :type needed: int
    :param row: the next row of out
    :type row: int
    :param out: the explanation
    :type out: NDArray

    :return: the next row, -1 when fewer than needed x_k exclude a
    :rtype: int
    """
    for k in range(len(domains) - 1):
        if needed <= 0:
            break
        if domains[k, DOMAIN_MIN] > a:
            row = write_literal(out, row, k, DOMAIN_MIN, a + 1)
            needed -= 1
        elif domains[k, DOMAIN_MAX] < a:
            row = write_literal(out, row, k, DOMAIN_MAX, a - 1)
            needed -= 1
    return row if needed <= 0 else -1


@njit(cache=True)
def explain_count_eq(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal or a failure of count_eq, sum_k (x_k == a) = c (design/proposals/lcg.md, 5.3), with the x_k
    fixed to a and the x_k that exclude a, in the bounds that the call read:

    - [c >= v]: v x_k fixed to a; [c <= v]: n - v x_k that exclude a;
    - a failure: [c <= m] and m + 1 x_k fixed to a, or [c >= m] and n - m + 1 x_k that exclude a;
    - x_i off a ([x_i >= a + 1] or [x_i <= a - 1]): [c <= m], m other x_k fixed to a, and the bound of x_i at a;
    - x_i on a ([x_i >= v] with v <= a, or [x_i <= v] with v >= a): [c >= m] and n - m other x_k that exclude a.

    The rules read the bounds at the start of the call, so they do not chain. Else the explanation is the naive one.

    :param domains: the bounds that the call read, the x_k then the counter c
    :type domains: NDArray
    :param parameters: the counted value a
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
    a = int(parameters[0])
    n = len(domains) - 1
    counter_min = domains[n, DOMAIN_MIN]
    counter_max = domains[n, DOMAIN_MAX]
    row = -1
    if var_idx < 0:
        fixed_nb = 0
        excluded_nb = 0
        for k in range(n):
            if domains[k, DOMAIN_MIN] > a or domains[k, DOMAIN_MAX] < a:
                excluded_nb += 1
            elif domains[k, DOMAIN_MIN] == a and domains[k, DOMAIN_MAX] == a:
                fixed_nb += 1
        if fixed_nb > counter_max:
            row = write_literal(out, 0, n, DOMAIN_MAX, counter_max)
            row = write_count_eq_fixed(domains, a, counter_max + 1, row, out)
        elif n - excluded_nb < counter_min:
            row = write_literal(out, 0, n, DOMAIN_MIN, counter_min)
            row = write_count_eq_excluded(domains, a, n - counter_min + 1, row, out)
    elif var_idx == n:
        if side == DOMAIN_MIN:
            row = write_count_eq_fixed(domains, a, value, 0, out)
        else:
            row = write_count_eq_excluded(domains, a, n - value, 0, out)
    elif (side == DOMAIN_MIN and value <= a) or (side == DOMAIN_MAX and value >= a):
        row = write_literal(out, 0, n, DOMAIN_MIN, counter_min)
        row = write_count_eq_excluded(domains, a, n - counter_min, row, out)
    elif (side == DOMAIN_MIN and value == a + 1) or (side == DOMAIN_MAX and value == a - 1):
        row = write_literal(out, 0, n, DOMAIN_MAX, counter_max)
        row = write_count_eq_fixed(domains, a, counter_max, row, out)
        if row >= 0:
            row = write_literal(out, row, var_idx, side, a)
    if row < 0:
        return explain_naive(domains, parameters, var_idx, side, value, out)
    return row
