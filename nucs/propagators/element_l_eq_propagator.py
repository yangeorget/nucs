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
from collections.abc import Sequence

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
from nucs.propagators.explanations import explain_naive, write_literal


def get_complexity_element_l_eq(n: int, parameters: NDArray) -> int:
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


def get_state_element_l_eq(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: the one cell it reports its changes in.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (0, 1)
    :rtype: tuple[int, int]
    """
    return 0, 1


@njit(cache=True)
def get_triggers_element_l_eq(n: int, variable: int, parameters: NDArray) -> int:
    """
    This propagator is triggered whenever there is a change in the domain of a variable.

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
def compute_domains_element_l_eq(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Enforces :math:`l_i = v`.

    :param domains: the domains of the variables,
           l is the list of the first n-2 domains,
           i is the (n-1)th domain,
           v is the last domain
    :type domains: NDArray
    :param parameters: the parameters of the propagator, it is unused
    :type parameters: NDArray
    :param prop_state: this propagator's state block, whose first cell is the change report
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    l = domains[:-2]
    i = domains[-2]
    v = domains[-1]
    # i could be updated only once
    # i and v are the only domains this can narrow, and old_v_min/old_v_max below already snapshot v
    old_i_min = i[DOMAIN_MIN]
    old_i_max = i[DOMAIN_MAX]
    l_changed = False
    i[DOMAIN_MIN] = max(i[DOMAIN_MIN], 0)
    i[DOMAIN_MAX] = min(i[DOMAIN_MAX], len(l) - 1)
    if i[DOMAIN_MIN] > i[DOMAIN_MAX]:
        return PROP_INCONSISTENCY  # no index of l left: the scan below would not narrow v, it would empty it
    l_v_min = sys.maxsize
    l_v_max = -sys.maxsize
    old_v_min = v[DOMAIN_MIN]
    old_v_max = v[DOMAIN_MAX]
    non_intersecting_idx = -1
    for idx in range(i[DOMAIN_MIN], i[DOMAIN_MAX] + 1):
        if old_v_max < l[idx, DOMAIN_MIN] or old_v_min > l[idx, DOMAIN_MAX]:  # no intersection
            if non_intersecting_idx == -1:
                non_intersecting_idx = idx
            if idx == i[DOMAIN_MIN]:
                i[DOMAIN_MIN] += 1
        else:  # intersection
            non_intersecting_idx = -1
            l_v_min = min(l_v_min, l[idx, DOMAIN_MIN])
            l_v_max = max(l_v_max, l[idx, DOMAIN_MAX])
    if non_intersecting_idx >= 0:
        i[DOMAIN_MAX] = non_intersecting_idx - 1
        if i[DOMAIN_MAX] < i[DOMAIN_MIN]:
            return PROP_INCONSISTENCY
    if l_v_min > old_v_min:
        v[DOMAIN_MIN] = l_v_min
    if l_v_max < old_v_max:
        v[DOMAIN_MAX] = l_v_max
    if i[DOMAIN_MIN] == i[DOMAIN_MAX]:
        idx = i[DOMAIN_MIN]
        if l[idx, DOMAIN_MIN] != v[DOMAIN_MIN] or l[idx, DOMAIN_MAX] != v[DOMAIN_MAX]:
            l[idx] = v
            l_changed = True
        if v[DOMAIN_MIN] == v[DOMAIN_MAX]:
            return PROP_ENTAILMENT
    if not (
        l_changed
        or i[DOMAIN_MIN] != old_i_min
        or i[DOMAIN_MAX] != old_i_max
        or v[DOMAIN_MIN] != old_v_min
        or v[DOMAIN_MAX] != old_v_max
    ):
        prop_state[0] = 0  # nothing written: the engine can skip the write-back scan
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def element_bound(domains: NDArray, parameters: NDArray, l_constant: bool, idx: int, side: int) -> int:
    """
    Returns a bound of an element of the list of an element constraint.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param l_constant: True when the list is the parameters, False when it is the first variables
    :type l_constant: bool
    :param idx: the index of the element
    :type idx: int
    :param side: DOMAIN_MIN or DOMAIN_MAX
    :type side: int

    :return: the bound
    :rtype: int
    """
    return int(parameters[idx]) if l_constant else int(domains[idx, side])


@njit(cache=True, inline="always")
def cut_above(
    domains: NDArray,
    parameters: NDArray,
    l_constant: bool,
    idx: int,
    v_max: int,
    row: int,
    out: NDArray,
    has_v_hi: bool,
    v_hi: int,
) -> tuple[int, bool, int]:
    """
    Explains why the index idx is cut, when the element is above v: [l_idx >= v_max + 1] and [v <= v_max], or, for a
    constant element, [v <= l_idx - 1] only, at the weakest value that all the cut indices allow.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param l_constant: True when the list is the parameters
    :type l_constant: bool
    :param idx: the index that is cut
    :type idx: int
    :param v_max: the maximum of v
    :type v_max: int
    :param row: the next row of the explanation
    :type row: int
    :param out: the explanation
    :type out: NDArray
    :param has_v_hi: whether the explanation needs [v <= v_hi]
    :type has_v_hi: bool
    :param v_hi: the value of the literal [v <= v_hi]
    :type v_hi: int

    :return: the next row; has_v_hi; v_hi
    :rtype: tuple[int, bool, int]
    """
    if l_constant:
        bound = element_bound(domains, parameters, l_constant, idx, DOMAIN_MIN) - 1
        return row, True, min(v_hi, bound) if has_v_hi else bound
    return write_literal(out, row, idx, DOMAIN_MIN, v_max + 1), True, v_max


@njit(cache=True, inline="always")
def cut_below(
    domains: NDArray,
    parameters: NDArray,
    l_constant: bool,
    idx: int,
    v_min: int,
    row: int,
    out: NDArray,
    has_v_lo: bool,
    v_lo: int,
) -> tuple[int, bool, int]:
    """
    Explains why the index idx is cut, when the element is below v: [l_idx <= v_min - 1] and [v >= v_min], or, for a
    constant element, [v >= l_idx + 1] only, at the weakest value that all the cut indices allow.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param l_constant: True when the list is the parameters
    :type l_constant: bool
    :param idx: the index that is cut
    :type idx: int
    :param v_min: the minimum of v
    :type v_min: int
    :param row: the next row of the explanation
    :type row: int
    :param out: the explanation
    :type out: NDArray
    :param has_v_lo: whether the explanation needs [v >= v_lo]
    :type has_v_lo: bool
    :param v_lo: the value of the literal [v >= v_lo]
    :type v_lo: int

    :return: the next row; has_v_lo; v_lo
    :rtype: tuple[int, bool, int]
    """
    if l_constant:
        bound = element_bound(domains, parameters, l_constant, idx, DOMAIN_MAX) + 1
        return row, True, max(v_lo, bound) if has_v_lo else bound
    return write_literal(out, row, idx, DOMAIN_MAX, v_min - 1), True, v_min


@njit(cache=True, inline="always")
def explain_element(
    domains: NDArray,
    parameters: NDArray,
    l_constant: bool,
    v_constant: bool,
    var_idx: int,
    side: int,
    value: int,
    out: NDArray,
) -> int:
    """
    Explains a literal, or a failure, of l[i] = v (design/proposals/lcg.md, 5.3), from the bounds that the call read.

    An index j of the range of i is cut when l[j] and v have no common value: [l_j >= v_max + 1] and [v <= v_max],
    or [l_j <= v_min - 1] and [v >= v_min]; with a constant list, only the literal of v, at the weakest value. The
    explanations:

    - a bound of i: the bound of i that the cut starts from, and why each index that is cut is cut;
    - a bound w of v: the bounds of i, and for each index of the range, the bound of l_j that is at or past w, or why
      the index is cut;
    - a bound of l_j: i is j, and the bound of v;
    - a failure: the bounds of i, and why each index of the range is cut.

    The propagator can fix i and then write l_j in the same call: then the bounds that it read do not fix i, and the
    explanation falls back to the naive one. It also falls back when the bounds do not force the literal.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: the parameters of the propagator
    :type parameters: NDArray
    :param l_constant: True when the list is the parameters (i, v), False when it is the first variables
    :type l_constant: bool
    :param v_constant: True when v is the first parameter (l, i), False when it is the last variable
    :type v_constant: bool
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
    n = len(domains)
    if l_constant:
        i_pos, v_pos, m = 0, 1, len(parameters)
    elif v_constant:
        i_pos, v_pos, m = n - 1, -1, n - 1
    else:
        i_pos, v_pos, m = n - 2, n - 1, n - 2
    v_min = int(parameters[0]) if v_constant else int(domains[v_pos, DOMAIN_MIN])
    v_max = int(parameters[0]) if v_constant else int(domains[v_pos, DOMAIN_MAX])
    i_min = int(domains[i_pos, DOMAIN_MIN])
    i_max = int(domains[i_pos, DOMAIN_MAX])
    lo = max(i_min, 0)
    hi = min(i_max, m - 1)
    row = 0
    # the bounds of v that the cut indices need: [v >= v_lo] when has_v_lo, [v <= v_hi] when has_v_hi
    has_v_lo = has_v_hi = False
    v_lo = v_min
    v_hi = v_max
    if var_idx == i_pos and side == DOMAIN_MIN:
        # the indices from lo to value - 1 are cut
        cut_lo, cut_hi = lo, value - 1
    elif var_idx == i_pos:
        cut_lo, cut_hi = value + 1, hi
    elif var_idx < 0:
        if hi < lo:
            # no index of the list in the range of i
            if i_max < 0:
                return write_literal(out, 0, i_pos, DOMAIN_MAX, -1)
            return write_literal(out, 0, i_pos, DOMAIN_MIN, m)
        cut_lo, cut_hi = lo, hi
    elif var_idx == v_pos:
        cut_lo, cut_hi = 1, 0
        for idx in range(lo, hi + 1):
            bound = element_bound(domains, parameters, l_constant, idx, side)
            if (side == DOMAIN_MIN and bound >= value) or (side == DOMAIN_MAX and bound <= value):
                if not l_constant:
                    row = write_literal(out, row, idx, side, value)
            elif element_bound(domains, parameters, l_constant, idx, DOMAIN_MIN) > v_max:
                row, has_v_hi, v_hi = cut_above(domains, parameters, l_constant, idx, v_max, row, out, has_v_hi, v_hi)
            elif element_bound(domains, parameters, l_constant, idx, DOMAIN_MAX) < v_min:
                row, has_v_lo, v_lo = cut_below(domains, parameters, l_constant, idx, v_min, row, out, has_v_lo, v_lo)
            else:
                return explain_naive(domains, parameters, var_idx, side, value, out)
    else:
        # a bound of the element var_idx, which the call made equal to v: i must be var_idx
        if i_min != var_idx or i_max != var_idx:
            return explain_naive(domains, parameters, var_idx, side, value, out)
        if (side == DOMAIN_MIN and value > v_min) or (side == DOMAIN_MAX and value < v_max):
            return explain_naive(domains, parameters, var_idx, side, value, out)
        # the constraint implies i >= 0 and i <= m - 1
        if var_idx > 0:
            row = write_literal(out, row, i_pos, DOMAIN_MIN, var_idx)
        if var_idx < m - 1:
            row = write_literal(out, row, i_pos, DOMAIN_MAX, var_idx)
        if not v_constant:
            row = write_literal(out, row, v_pos, side, value)
        return row
    for idx in range(cut_lo, cut_hi + 1):
        if idx < 0 or idx >= m:
            return explain_naive(domains, parameters, var_idx, side, value, out)
        if element_bound(domains, parameters, l_constant, idx, DOMAIN_MIN) > v_max:
            row, has_v_hi, v_hi = cut_above(domains, parameters, l_constant, idx, v_max, row, out, has_v_hi, v_hi)
        elif element_bound(domains, parameters, l_constant, idx, DOMAIN_MAX) < v_min:
            row, has_v_lo, v_lo = cut_below(domains, parameters, l_constant, idx, v_min, row, out, has_v_lo, v_lo)
        else:
            return explain_naive(domains, parameters, var_idx, side, value, out)
    if not v_constant:
        if has_v_lo:
            row = write_literal(out, row, v_pos, DOMAIN_MIN, v_lo)
        if has_v_hi:
            row = write_literal(out, row, v_pos, DOMAIN_MAX, v_hi)
    # the bounds of i that the cut, or the range, starts from, when the constraint does not imply them
    if (var_idx != i_pos or side == DOMAIN_MIN) and i_min > 0:
        row = write_literal(out, row, i_pos, DOMAIN_MIN, i_min)
    if (var_idx != i_pos or side == DOMAIN_MAX) and i_max < m - 1:
        row = write_literal(out, row, i_pos, DOMAIN_MAX, i_max)
    return row


@njit(cache=True)
def explain_element_l_eq(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of l[i] = v, where l, i and v are variables.

    :param domains: the bounds that the call read: l, then i, then v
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
    return explain_element(domains, parameters, False, False, var_idx, side, value, out)
