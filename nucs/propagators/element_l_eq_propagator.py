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
    PROP_CONSISTENCY,
    PROP_ENTAILMENT,
    PROP_INCONSISTENCY,
)
from nucs.numba_helper import njit_no_refcount
from nucs.propagators.explanations import explain_naive, write_literal
from nucs.propagators.guards import clear_guard, guard_nothing, tighten_guard

# The cells of the state block, before the guards.
STATE_ELEMENT_GUARDS = 0  # whether the guards are valid, trailed
STATE_ELEMENT_REPORT = 1
STATE_ELEMENT_STARTED = 2  # 0 until a call writes the guards
STATE_ELEMENT_WATCHED = 3  # the variables of l whose changes can need a call; the guards of the others accept all
STATE_ELEMENT_WATCHED_NB = 4


def get_state_element_l_eq(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of the state block, without the cells that the engine adds for the guards.

    :param n: the number of variables, unused here
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb)
    :rtype: tuple[int, int]
    """
    return 0, 2 + STATE_ELEMENT_WATCHED_NB  # the report, whether the guards were written, the watched variables


@njit(cache=True, inline="always")
def guard_element(
    prop_state: NDArray, var_nb: int, l_nb: int, i: NDArray, v_min: int, v_max: int, v_min_idx: int, v_max_idx: int
) -> None:
    """
    Writes the guards of the list l of l_i = v, when a call leaves the propagator at its fixpoint.

    While i is not bound, the propagator never filters l, and only four of its variables matter: the ends of i, which
    must have a value in common with v, and one variable for each bound of v. When i is bound, only l_i matters, and each
    of its changes needs a call. i and v have no guard.

    The four variables depend on the domains of the node, so the guards are local (see nucs.propagators.guards). The
    guards of the other variables accept all the changes, so a call writes only those of the variables that were watched
    before and of those that are watched now: the cost does not depend on the size of l.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param var_nb: the number of variables of the propagator
    :type var_nb: int
    :param l_nb: the number of variables of l, which are the first ones
    :type l_nb: int
    :param i: the domain of i
    :type i: NDArray
    :param v_min: the minimum of v
    :type v_min: int
    :param v_max: the maximum of v
    :type v_max: int
    :param v_min_idx: the index of a variable of l that contains the minimum of v, between the ends of i
    :type v_min_idx: int
    :param v_max_idx: the index of a variable of l that contains the maximum of v, between the ends of i
    :type v_max_idx: int
    """
    if prop_state[STATE_ELEMENT_STARTED]:
        for cell in range(STATE_ELEMENT_WATCHED, STATE_ELEMENT_WATCHED + STATE_ELEMENT_WATCHED_NB):
            guard_nothing(prop_state, var_nb, prop_state[cell])
    else:
        prop_state[STATE_ELEMENT_STARTED] = 1
        for idx in range(l_nb):
            guard_nothing(prop_state, var_nb, idx)
    prop_state[STATE_ELEMENT_WATCHED] = i[DOMAIN_MIN]
    prop_state[STATE_ELEMENT_WATCHED + 1] = i[DOMAIN_MAX]
    prop_state[STATE_ELEMENT_WATCHED + 2] = v_min_idx
    prop_state[STATE_ELEMENT_WATCHED + 3] = v_max_idx
    if i[DOMAIN_MIN] == i[DOMAIN_MAX]:
        clear_guard(prop_state, var_nb, i[DOMAIN_MIN])
    else:
        # a variable can be watched for more than one reason
        tighten_guard(prop_state, var_nb, i[DOMAIN_MIN], v_max + 1, v_min - 1)
        tighten_guard(prop_state, var_nb, i[DOMAIN_MAX], v_max + 1, v_min - 1)
        tighten_guard(prop_state, var_nb, v_min_idx, v_min + 1, v_min - 1)
        tighten_guard(prop_state, var_nb, v_max_idx, v_max + 1, v_max - 1)
    prop_state[STATE_ELEMENT_GUARDS] = 1


@njit_no_refcount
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
    :param prop_state: this propagator's state block, whose cells are STATE_ELEMENT_*, then the guards
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    l = domains[:-2]
    i = domains[-2]
    v = domains[-1]
    # only i and v can narrow here; old_v_min and old_v_max below already copy v
    old_i_min = i[DOMAIN_MIN]
    old_i_max = i[DOMAIN_MAX]
    l_changed = False
    i[DOMAIN_MIN] = max(i[DOMAIN_MIN], 0)
    i[DOMAIN_MAX] = min(i[DOMAIN_MAX], len(l) - 1)
    if i[DOMAIN_MIN] > i[DOMAIN_MAX]:
        return PROP_INCONSISTENCY  # no index of l is left: the scan below would empty v
    l_v_min = sys.maxsize
    l_v_max = -sys.maxsize
    l_v_min_idx = l_v_max_idx = -1  # the variables of l that support the bounds of v
    old_v_min = v[DOMAIN_MIN]
    old_v_max = v[DOMAIN_MAX]
    non_intersecting_idx = -1
    for idx in range(i[DOMAIN_MIN], i[DOMAIN_MAX] + 1):
        if old_v_max < l[idx, DOMAIN_MIN] or old_v_min > l[idx, DOMAIN_MAX]:
            if non_intersecting_idx == -1:
                non_intersecting_idx = idx
            if idx == i[DOMAIN_MIN]:
                i[DOMAIN_MIN] += 1
        else:
            non_intersecting_idx = -1
            if l[idx, DOMAIN_MIN] < l_v_min:
                l_v_min = l[idx, DOMAIN_MIN]
                l_v_min_idx = idx
            if l[idx, DOMAIN_MAX] > l_v_max:
                l_v_max = l[idx, DOMAIN_MAX]
                l_v_max_idx = idx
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
            l[idx, DOMAIN_MIN] = v[DOMAIN_MIN]
            l[idx, DOMAIN_MAX] = v[DOMAIN_MAX]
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
        prop_state[STATE_ELEMENT_REPORT] = 0  # no write: the engine skips the scan
    guard_element(prop_state, len(domains), len(l), i, int(v[DOMAIN_MIN]), int(v[DOMAIN_MAX]), l_v_min_idx, l_v_max_idx)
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
    Explains why index idx is cut when the element is above v: [l_idx >= v_max + 1] and [v <= v_max], or for a constant
    element only [v <= l_idx - 1], at the weakest value that all the cut indices allow.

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
    Explains why index idx is cut when the element is below v: [l_idx <= v_min - 1] and [v >= v_min], or for a constant
    element only [v >= l_idx + 1], at the weakest value that all the cut indices allow.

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
    Explains a literal or a failure of l[i] = v (design/proposals/lcg.md, 5.3), from the bounds that the call read.

    Index j is cut when l[j] and v have no common value: [l_j >= v_max + 1] and [v <= v_max], or
    [l_j <= v_min - 1] and [v >= v_min]; with a constant list, only the literal of v, at the weakest value.

    - a bound of i: the bound of i where the cut starts, and why each cut index is cut;
    - a bound w of v: the bounds of i, and for each index, the bound of l_j at or past w, or why it is cut;
    - a bound of l_j: i is j, and the bound of v;
    - a failure: the bounds of i, and why each index is cut.

    When the call fixed i and then wrote l_j, or when the bounds do not force the literal, the explanation is the
    naive one.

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
    # the bounds of v that the cut indices need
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
    # the bounds of i that the cut or the range starts from, when the constraint does not imply them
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
