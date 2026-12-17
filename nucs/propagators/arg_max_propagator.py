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
from nucs.propagators.explanations import INT32_MIN, explain_naive, write_literal
from nucs.propagators.max_eq_propagator import extremum_bound, write_extremum_literal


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
def narrow_extremum_bound(domains: NDArray, is_max: bool, i: int, side: int, value: int) -> None:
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
    """
    if not is_max:
        side = DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN
        value = -value
    if side == DOMAIN_MIN:
        domains[i, DOMAIN_MIN] = max(domains[i, DOMAIN_MIN], value)
    else:
        domains[i, DOMAIN_MAX] = min(domains[i, DOMAIN_MAX], value)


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
def find_largest_min(domains: NDArray, is_max: bool, n: int) -> tuple[int, int]:
    """
    Finds the largest minimum a of the x_i, and the first x_i with it: the maximum is at least a.

    :param domains: the domains of the variables: the x_i, then the index
    :type domains: NDArray
    :param is_max: True for arg_max, False for arg_min
    :type is_max: bool
    :param n: the number of x_i
    :type n: int

    :return: a and the first i such that the minimum of x_i is a, as seen by arg_max
    :rtype: tuple[int, int]
    """
    a = extremum_bound(domains, is_max, 0, DOMAIN_MIN)
    first = 0
    for j in range(1, n):
        x_min = extremum_bound(domains, is_max, j, DOMAIN_MIN)
        if x_min > a:
            a = x_min
            first = j
    return a, first


@njit(cache=True, inline="always")
def find_candidates(domains: NDArray, is_max: bool, n: int, offset: int, a: int, first: int) -> tuple[int, int]:
    """
    Finds the positions of the first and the last candidates for the first maximum, in the bounds of the index.

    :param domains: the domains of the variables: the x_i, then the index
    :type domains: NDArray
    :param is_max: True for arg_max, False for arg_min
    :type is_max: bool
    :param n: the number of x_i
    :type n: int
    :param offset: the index of x_0
    :type offset: int
    :param a: the largest minimum of the x_i, as seen by arg_max
    :type a: int
    :param first: the first i such that the minimum of x_i is a
    :type first: int

    :return: the positions lo and hi, with lo > hi when no position is a candidate
    :rtype: tuple[int, int]
    """
    lo = max(int(domains[n, DOMAIN_MIN]) - offset, 0)
    hi = min(int(domains[n, DOMAIN_MAX]) - offset, n - 1)
    while lo <= hi and not is_arg_extremum_candidate(domains, is_max, lo, a, first):
        lo += 1
    while hi > lo and not is_arg_extremum_candidate(domains, is_max, hi, a, first):
        hi -= 1
    return lo, hi


@njit(cache=True, inline="always")
def find_largest_max(domains: NDArray, is_max: bool, lo: int, hi: int) -> tuple[int, int]:
    """
    Finds the largest maximum u of the x_i from position lo to position hi, and the first x_i with it: the maximum is
    at most u.

    :param domains: the domains of the variables: the x_i, then the index
    :type domains: NDArray
    :param is_max: True for arg_max, False for arg_min
    :type is_max: bool
    :param lo: the first candidate
    :type lo: int
    :param hi: the last candidate
    :type hi: int

    :return: u and the first i such that the maximum of x_i is u, as seen by arg_max
    :rtype: tuple[int, int]
    """
    u = extremum_bound(domains, is_max, lo, DOMAIN_MAX)
    first_u = lo
    for i in range(lo + 1, hi + 1):
        x_max = extremum_bound(domains, is_max, i, DOMAIN_MAX)
        if x_max > u:
            u = x_max
            first_u = i
    return u, first_u


@njit(cache=True, inline="always")
def compute_domains_arg_extremum(domains: NDArray, parameters: NDArray, is_max: bool) -> int:
    """
    Filters the index of the first maximum (arg_max), or of the first minimum (arg_min) through the negation of all
    the values. The result is bounds consistent.

    One pass is idempotent. The caps do not change an index that can be the first maximum: such an x_i before the
    first candidate with u is already below u, and no candidate is above u. Thus the caps change only the x_j out of
    the index bounds. When the index is fixed, its minimum becomes the largest minimum, and the index stays a
    candidate.

    The only failure is a box with no candidate. A cap cannot empty a domain: an x_j with a minimum above u makes
    the largest minimum a larger than u, and then no candidate can reach a.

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
    offset = int(parameters[0])
    a, first = find_largest_min(domains, is_max, n)
    lo, hi = find_candidates(domains, is_max, n, offset, a, first)
    if lo > hi:
        return PROP_INCONSISTENCY
    domains[n, DOMAIN_MIN] = lo + offset
    domains[n, DOMAIN_MAX] = hi + offset
    # an x_j before the first candidate with u loses the tie with it
    u, first_u = find_largest_max(domains, is_max, lo, hi)
    for j in range(n):
        narrow_extremum_bound(domains, is_max, j, DOMAIN_MAX, u - 1 if j < first_u else u)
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


@njit(cache=True, inline="always")
def write_index_reason(
    domains: NDArray,
    is_max: bool,
    offset: int,
    p: int,
    q: int,
    first: int,
    first_min: int,
    out: NDArray,
    row: int,
) -> int:
    """
    Writes the literals that keep the position of the index from p to q: the bounds of the index, and, for each
    position between these bounds and [p, q], literals that make the position unable to be the first maximum. The
    witness of these positions is x_first, which also reaches first_min. With p > q, the literals keep the index out
    of all the positions.

    :param domains: the bounds that the call read: the x_i, then the index
    :type domains: NDArray
    :param is_max: True for arg_max, False for arg_min
    :type is_max: bool
    :param offset: the index of x_0
    :type offset: int
    :param p: the smallest position to keep
    :type p: int
    :param q: the largest position to keep
    :type q: int
    :param first: the first i such that the minimum of x_i is the largest minimum
    :type first: int
    :param first_min: a value that the literal on x_first must also give, as seen by arg_max; the smallest int32
        when there is none
    :type first_min: int
    :param out: the explanation
    :type out: NDArray
    :param row: the first row to write
    :type row: int

    :return: the next row
    :rtype: int
    """
    n = len(domains) - 1
    lo = int(domains[n, DOMAIN_MIN]) - offset
    hi = int(domains[n, DOMAIN_MAX]) - offset
    if lo > 0 and p > 0:
        row = write_literal(out, row, n, DOMAIN_MIN, lo + offset)
    if hi < n - 1 and q < n - 1:
        row = write_literal(out, row, n, DOMAIN_MAX, hi + offset)
    # the positions that the bounds of the index allow, out of [p, q]: [lo, p) and (q, hi]
    below_end = min(p, hi + 1, n)
    above_start = max(q + 1, lo, 0, below_end)
    above_end = min(hi + 1, n)
    # the smallest value of x_first that excludes all these positions; it makes their literals as weak as possible
    t = first_min
    for i in range(max(lo, 0), below_end):
        t = max(t, extremum_bound(domains, is_max, i, DOMAIN_MAX) + 1 - (1 if first < i else 0))
    for i in range(above_start, above_end):
        t = max(t, extremum_bound(domains, is_max, i, DOMAIN_MAX) + 1 - (1 if first < i else 0))
    if t == INT32_MIN:
        return row
    row = write_extremum_literal(out, row, is_max, first, DOMAIN_MIN, t)
    for i in range(max(lo, 0), below_end):
        row = write_extremum_literal(out, row, is_max, i, DOMAIN_MAX, t - 1 + (1 if first < i else 0))
    for i in range(above_start, above_end):
        row = write_extremum_literal(out, row, is_max, i, DOMAIN_MAX, t - 1 + (1 if first < i else 0))
    return row


@njit(cache=True, inline="always")
def explain_arg_extremum(
    domains: NDArray, parameters: NDArray, is_max: bool, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of arg_max, or of arg_min through the negation of all the values, from the
    bounds that the call read (design/proposals/lcg.md, 5.3). A position i is not a candidate because
    [x_first >= t] and [x_i <= t - 1], or [x_i <= t] when first comes before i, with the smallest t that excludes all
    the positions to explain:

    - [index >= v] or [index <= v]: the bound of the index that the call read, and the positions between it and v;
    - [x_j <= w], for an x_j out of the candidates lo to hi: the candidates, and [x_i <= w], or [x_i <= w + 1] when j
      comes before i, for each candidate i;
    - [x_i >= w], for a fixed index i: the index, and [x_first >= w], or [x_first >= w - 1] when first comes before i;
    - a failure, which is always a box with no candidate: the bounds of the index, and all the positions between them.

    When the bounds do not give the literal by these rules, the explanation falls back to the naive one.

    :param domains: the bounds that the call read: the x_i, then the index
    :type domains: NDArray
    :param parameters: the parameters: the index of x_0
    :type parameters: NDArray
    :param is_max: True for arg_max, False for arg_min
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
    n = len(domains) - 1
    offset = int(parameters[0])
    a, first = find_largest_min(domains, is_max, n)
    lo, hi = find_candidates(domains, is_max, n, offset, a, first)
    if var_idx == n:
        if side == DOMAIN_MIN:
            return write_index_reason(domains, is_max, offset, value - offset, n - 1, first, INT32_MIN, out, 0)
        return write_index_reason(domains, is_max, offset, 0, value - offset, first, INT32_MIN, out, 0)
    if lo > hi:
        if var_idx < 0:
            last = min(int(domains[n, DOMAIN_MAX]) - offset, n - 1)
            return write_index_reason(domains, is_max, offset, last + 1, last, first, INT32_MIN, out, 0)
        return explain_naive(domains, parameters, var_idx, side, value, out)
    # the literal, as seen by arg_max
    max_side = side if is_max else (DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN)
    max_value = value if is_max else -value
    if var_idx >= 0 and max_side == DOMAIN_MAX and (var_idx < lo or var_idx > hi):
        # x_j is at most the maximum, and is below it when it comes before the index
        row = write_index_reason(domains, is_max, offset, lo, hi, first, INT32_MIN, out, 0)
        for i in range(lo, hi + 1):
            row = write_extremum_literal(out, row, is_max, i, DOMAIN_MAX, max_value + (1 if var_idx < i else 0))
        return row
    if var_idx >= 0 and max_side == DOMAIN_MIN and lo == hi == var_idx and first != var_idx:
        first_min = max_value - (1 if first < var_idx else 0)
        return write_index_reason(domains, is_max, offset, lo, hi, first, first_min, out, 0)
    return explain_naive(domains, parameters, var_idx, side, value, out)


@njit(cache=True)
def explain_arg_max(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of arg_max.

    :param domains: the bounds that the call read: the x_i, then the index
    :type domains: NDArray
    :param parameters: the parameters: the index of x_0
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
    return explain_arg_extremum(domains, parameters, True, var_idx, side, value, out)
