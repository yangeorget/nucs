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
import math
from collections.abc import Sequence

import numpy as np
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
from nucs.propagators.explanations import EXPLAIN_VAR_IDX, explain_naive, write_literal

SORT_MAX_N = 64  # above this arity, np.argsort amortizes its fixed cost and beats the insertion sort
# Above SORT_MAX_N, how many shifts per variable a warm insertion sort may spend before handing over to
# np.argsort. The shifts spent before giving up are what a decorrelated permutation pays on top of np.argsort,
# and they cost most relative to it at small n, where np.argsort is itself cheap: measured decorrelated
# overhead at n=128/512/2048/8192 is +31/+8/+7/+4% for 4, against +56/+25/+10/+9% for 8. Against that, 4 and 8
# buy the same thing -- both re-sort a node that moved 8 bounds in ~1/9th of np.argsort's time at n=512, and a
# node that moved one in ~1/17th. 8 only pulls ahead once tens of bounds have moved, by which point it is
# barely better than np.argsort anyway, so 4 takes the cheaper worst case.
SORT_WARM_BUDGET_FACTOR = 4


def get_complexity_alldifferent(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return int(n * math.log(n))


def get_state_alldifferent(n: int, parameters: Sequence[int]) -> tuple[int, int]:
    """
    Returns the size of this propagator's state block: a persistent cold/warm flag plus warm-started sort
    permutations, plus the scratch space compute_domains_alldifferent used to allocate with np.empty on
    every call.

    A stale permutation is still a valid permutation, and a stale bounds/t/d/h/ranks scratch region is
    always fully overwritten before it is read (see compute_domains_alldifferent), so the whole block is
    an untrailed hint: staleness costs time, never correctness, and nothing here needs restoring on
    backtrack.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: Sequence[int]

    :return: (trailed_nb, hint_nb) = (0, 2 + 4n + 4 * bounds_nb)
    :rtype: tuple[int, int]
    """
    bounds_nb = 2 * (n + 1)
    # one cell for the change this propagator reports to the engine, one for its own cold flag, then the
    # permutations and the scratch
    return 0, 2 + 4 * n + 4 * bounds_nb


@njit(cache=True)
def get_triggers_alldifferent(n: int, variable: int, parameters: NDArray) -> int:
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
def path_set(t: NDArray, start: int, end: int, value: int) -> None:
    """
    Sets t[start], t[t[start]], ..., a[idx] to value until a[idx] = end.

    :param t: an array of pointers
    :type t: NDArray
    :param start: an index
    :type start: int
    :param end: an index
    :type end: int
    :param value: a value
    :type value: int
    """
    while (p := start) != end:
        start = t[p]
        t[p] = value


@njit(cache=True)
def path_min(t: NDArray, i: int) -> int:
    """
    Follows i, t[i], t[t[i], ... until it stops decreasing.

    :param t: an array of pointers
    :type t: NDArray
    :param i: an index
    :type i: int

    :return: the index found
    :rtype: int
    """
    while t[i] < i:
        i = t[i]
    return i


@njit(cache=True)
def path_max(t: NDArray, i: int) -> int:
    """
    Follows i, t[i], t[t[i], ... until it stops increasing.

    :param t: an array of pointers
    :type t: NDArray
    :param i: an index
    :type i: int

    :return: the index found
    :rtype: int
    """
    while t[i] > i:
        i = t[i]
    return i


@njit(cache=True)
def update_bounds(
    bounds: NDArray,
    n: int,
    domains: NDArray,
    ranks: NDArray,
    min_sorted_vars: NDArray,
    max_sorted_vars: NDArray,
) -> int:
    min_value = domains[min_sorted_vars[0], DOMAIN_MIN]
    max_value = domains[max_sorted_vars[0], DOMAIN_MAX] + 1
    bounds[0] = last = min_value - 2
    i = j = nb = 0
    while True:
        if i < n and min_value <= max_value:
            if min_value != last:
                nb += 1
                bounds[nb] = last = min_value
            ranks[min_sorted_vars[i], DOMAIN_MIN] = nb
            i += 1
            if i < n:
                min_value = domains[min_sorted_vars[i], DOMAIN_MIN]
        else:
            if max_value != last:
                nb += 1
                bounds[nb] = last = max_value
            ranks[max_sorted_vars[j], DOMAIN_MAX] = nb
            j += 1
            if j == n:
                break
            max_value = domains[max_sorted_vars[j], DOMAIN_MAX] + 1
    bounds[nb + 1] = bounds[nb] + 2
    return nb


@njit(cache=True)
def filter_lower(
    n: int,
    nb: int,
    t: NDArray,
    d: NDArray,
    h: NDArray,
    bounds: NDArray,
    domains: NDArray,
    ranks: NDArray,
    max_sorted_vars: NDArray,
) -> tuple[bool, bool]:
    changed = False
    for i in range(1, nb + 2):
        i1 = i - 1
        t[i] = h[i] = i1
        d[i] = bounds[i] - bounds[i1]
    for i in range(n):
        x = ranks[max_sorted_vars[i], DOMAIN_MIN]
        y = ranks[max_sorted_vars[i], DOMAIN_MAX]
        z = path_max(t, x + 1)
        j = t[z]
        d[z] -= 1
        if d[z] == 0:
            t[z] = z + 1
            z = path_max(t, t[z])
            t[z] = j
        delta = d[z] + bounds[y] - bounds[z]
        if delta < 0:  # moved above the path compression which is not the case in the paper
            return False, changed
        path_set(t, x + 1, z, z)  # path compression
        if h[x] > x:
            w = path_max(h, h[x])
            # tested rather than written blind: the write is a no-op whenever the Hall interval does not
            # actually move the bound, and telling the two apart is the whole of what the engine needs
            variable = max_sorted_vars[i]
            if domains[variable, DOMAIN_MIN] != bounds[w]:
                domains[variable, DOMAIN_MIN] = bounds[w]
                changed = True
            path_set(h, x, w, w)  # path compression
        if delta == 0:
            j1 = j - 1
            path_set(h, h[y], j1, y)  # mark hall interval
            h[y] = j1  # hall interval[bounds[j], bounds[y]]
    return True, changed


@njit(cache=True)
def filter_upper(
    n: int,
    nb: int,
    t: NDArray,
    d: NDArray,
    h: NDArray,
    bounds: NDArray,
    domains: NDArray,
    ranks: NDArray,
    min_sorted_vars: NDArray,
) -> tuple[bool, bool]:
    changed = False
    for i in range(nb + 1):
        i1 = i + 1
        t[i] = h[i] = i1
        d[i] = bounds[i1] - bounds[i]
    for i in range(n - 1, -1, -1):
        x = ranks[min_sorted_vars[i], DOMAIN_MAX]
        y = ranks[min_sorted_vars[i], DOMAIN_MIN]
        z = path_min(t, x - 1)
        j = t[z]
        d[z] -= 1
        if d[z] == 0:
            t[z] = z - 1
            z = path_min(t, t[z])
            t[z] = j
        delta = d[z] + bounds[z] - bounds[y]
        if delta < 0:  # moved above the path compression which is not the case in the paper
            return False, changed
        path_set(t, x - 1, z, z)  # path compression
        if h[x] < x:
            w = path_min(h, h[x])
            variable = min_sorted_vars[i]
            if domains[variable, DOMAIN_MAX] != bounds[w] - 1:
                domains[variable, DOMAIN_MAX] = bounds[w] - 1
                changed = True
            path_set(h, x, w, w)  # path compression
        if delta == 0:
            j1 = j + 1
            path_set(h, h[y], j1, y)  # mark hall interval
            h[y] = j1  # hall interval[bounds[j], bounds[y]]
    return True, changed


@njit(cache=True, inline="always")
def argsort_into(sorted_vars: NDArray, domains: NDArray, bound: int) -> None:
    """
    Sorts the variables by their given bound, writing the permutation into sorted_vars.

    Below SORT_MAX_N, an insertion sort on the preallocated int32 output beats np.argsort, whose fixed cost
    (allocating an int64 result, copying the strided bound column, then narrowing to int32) dominates at small n.
    Inlined: as a separately cached function it would add a per-process load cost to every solver run.

    :param sorted_vars: the array of variables to sort, modified in place
    :type sorted_vars: NDArray
    :param domains: the domains of the variables
    :type domains: NDArray
    :param bound: DOMAIN_MIN or DOMAIN_MAX, the bound to sort on
    :type bound: int
    """
    n = len(sorted_vars)
    if n > SORT_MAX_N:
        sorted_vars[:] = np.argsort(domains[:, bound])
        return
    for i in range(n):
        sorted_vars[i] = i
    for i in range(1, n):
        var = sorted_vars[i]
        value = domains[var, bound]
        j = i - 1
        while j >= 0 and domains[sorted_vars[j], bound] > value:
            sorted_vars[j + 1] = sorted_vars[j]
            j -= 1
        sorted_vars[j + 1] = var


@njit(cache=True, inline="always")
def argsort_into_warm(sorted_vars: NDArray, domains: NDArray, bound: int) -> None:
    """
    Re-sorts sorted_vars by their given bound, warm-starting from its own current contents instead of
    re-seeding identity order.

    sorted_vars is assumed to already hold a permutation of range(len(sorted_vars)) -- possibly stale,
    but still a permutation, since a stored one is only ever written by this function or by argsort_into.
    The insertion sort below is then exactly argsort_into's, minus the identity reseed: cost is
    O(n + inversions since the previous call) rather than relative to identity order, which is what
    removes the identity-seeded sort's O(n^2) cliff when sort keys decorrelate from variable index.

    Warm-starting bounds the cost by the number of inversions but does not bound it: after a backtrack to a
    distant node the stored permutation is decorrelated from the keys and the insertion sort degenerates to
    O(n^2). Above SORT_MAX_N that needs a ceiling, but argsort_into's unconditional np.argsort is the wrong
    one -- it pays the O(n log n) fixed cost on every call to insure against a case most calls are not in,
    and so gives up the warm start exactly where n makes it worth most. Instead the sort runs on a budget of
    SORT_WARM_BUDGET_FACTOR shifts per variable and falls back only once it blows it, which is self-tuning:
    a call after a decision that moved a few bounds finishes far inside the budget, a post-jump permutation blows it after
    a bounded amount of wasted work. Below SORT_MAX_N no budget is applied -- it could never bind there
    (insertion sort shifts at most n(n-1)/2 < n * n times) and testing it is not free.

    :param sorted_vars: the permutation to re-sort, modified in place
    :type sorted_vars: NDArray
    :param domains: the domains of the variables
    :type domains: NDArray
    :param bound: DOMAIN_MIN or DOMAIN_MAX, the bound to sort on
    :type bound: int
    """
    n = len(sorted_vars)
    if n <= SORT_MAX_N:  # unbudgeted: the budget could not bind, and the counter it needs is not free
        for i in range(1, n):
            var = sorted_vars[i]
            value = domains[var, bound]
            j = i - 1
            while j >= 0 and domains[sorted_vars[j], bound] > value:
                sorted_vars[j + 1] = sorted_vars[j]
                j -= 1
            sorted_vars[j + 1] = var
        return
    budget = SORT_WARM_BUDGET_FACTOR * n
    shifts = 0
    for i in range(1, n):
        var = sorted_vars[i]
        value = domains[var, bound]
        j = i - 1
        while j >= 0 and domains[sorted_vars[j], bound] > value:
            sorted_vars[j + 1] = sorted_vars[j]
            j -= 1
        sorted_vars[j + 1] = var
        # counted once per variable rather than per shift, and only above SORT_MAX_N, so the budget costs
        # one add and one compare per variable on the path that can actually blow it
        shifts += i - 1 - j
        if shifts > budget:
            # sorted_vars is still a permutation -- an insertion sort only ever permutes it -- and np.argsort
            # overwrites it outright, so giving up partway through is safe
            sorted_vars[:] = np.argsort(domains[:, bound])
            return


@njit(cache=True)
def compute_domains_alldifferent(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Enforces that :math:`x_i<>x_j\\ when\\ i<>j`.

    Adapted from "A fast and simple algorithm for bounds consistency of the alldifferent constraint".

    :param domains: the domains of the variables, x is an alias for domains
    :type domains: NDArray
    :param parameters: either empty or offsets
    :type parameters: NDArray
    :param prop_state: this propagator's state block:
                       [flag, min_sorted_vars[n], max_sorted_vars[n], bounds, t, d, h, ranks], sized by get_state_alldifferent
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    n = len(domains)
    has_offsets = len(parameters) != 0
    if has_offsets:
        offsets = parameters[:, np.newaxis]
        domains += offsets
    bounds_nb = 2 * (n + 1)
    # cell 0 is the change report the engine pre-sets and reads back; this propagator's own state follows
    min_sorted_vars = prop_state[2 : 2 + n]
    max_sorted_vars = prop_state[2 + n : 2 + 2 * n]
    scratch = prop_state[2 + 2 * n :]
    bounds = scratch[:bounds_nb]
    t = scratch[bounds_nb : 2 * bounds_nb]  # critical capacity pointers
    d = scratch[2 * bounds_nb : 3 * bounds_nb]  # differences between critical capacities
    h = scratch[3 * bounds_nb : 4 * bounds_nb]  # Hall interval pointers
    ranks = scratch[4 * bounds_nb :].reshape(n, 2)
    if prop_state[1] == 0:  # cold: the block is zeroed at solver init, so 0 means never called on this block
        prop_state[1] = 1
        argsort_into(min_sorted_vars, domains, DOMAIN_MIN)
        argsort_into(max_sorted_vars, domains, DOMAIN_MAX)
    else:
        argsort_into_warm(min_sorted_vars, domains, DOMAIN_MIN)
        argsort_into_warm(max_sorted_vars, domains, DOMAIN_MAX)
    ground = True
    for i in range(n):
        if domains[i, DOMAIN_MIN] != domains[i, DOMAIN_MAX]:
            ground = False
            break
    nb = update_bounds(bounds, n, domains, ranks, min_sorted_vars, max_sorted_vars)
    lower_ok, lower_changed = filter_lower(n, nb, t, d, h, bounds, domains, ranks, max_sorted_vars)
    if not lower_ok:
        return PROP_INCONSISTENCY
    upper_ok, upper_changed = filter_upper(n, nb, t, d, h, bounds, domains, ranks, min_sorted_vars)
    if not upper_ok:
        return PROP_INCONSISTENCY
    if has_offsets:
        domains -= offsets
    if ground:
        # all the variables were ground and pairwise distinct: the constraint stays true in the subtree
        return PROP_ENTAILMENT
    if not (lower_changed or upper_changed):
        prop_state[0] = 0  # nothing written: the engine can skip the write-back scan
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def alldifferent_bound(domains: NDArray, parameters: NDArray, negated: bool, y: int, side: int) -> int:
    """
    Returns a bound of the shifted value s_y = y + o_y, or of -s_y when the values are negated.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: either empty or the offsets o_y
    :type parameters: NDArray
    :param negated: True to negate the shifted values
    :type negated: bool
    :param y: the variable
    :type y: int
    :param side: DOMAIN_MIN for the lower bound, DOMAIN_MAX for the upper bound
    :type side: int

    :return: the bound
    :rtype: int
    """
    offset = int(parameters[y]) if len(parameters) != 0 else 0
    if negated:
        return -(int(domains[y, DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN]) + offset)
    return int(domains[y, side]) + offset


@njit(cache=True, inline="always")
def write_alldifferent_literal(
    out: NDArray, row: int, parameters: NDArray, negated: bool, y: int, side: int, value: int
) -> int:
    """
    Writes a literal on the shifted value of a variable, [s_y >= value] or [s_y <= value], as a literal of y.

    :param out: the explanation
    :type out: NDArray
    :param row: the row to write
    :type row: int
    :param parameters: either empty or the offsets o_y
    :type parameters: NDArray
    :param negated: True when the shifted values are negated
    :type negated: bool
    :param y: the variable
    :type y: int
    :param side: DOMAIN_MIN for [s_y >= value], DOMAIN_MAX for [s_y <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int

    :return: the next row
    :rtype: int
    """
    offset = int(parameters[y]) if len(parameters) != 0 else 0
    if negated:
        return write_literal(out, row, y, DOMAIN_MAX if side == DOMAIN_MIN else DOMAIN_MIN, -value - offset)
    return write_literal(out, row, y, side, value - offset)


@njit(cache=True, inline="always")
def write_alldifferent_interval(
    domains: NDArray, parameters: NDArray, negated: bool, x: int, a: int, b: int, needed: int, row: int, out: NDArray
) -> int:
    """
    Writes [s_y >= a] and [s_y <= b] for the first needed variables y other than x whose shifted values are inside
    [a, b].

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: either empty or the offsets o_y
    :type parameters: NDArray
    :param negated: True when the shifted values are negated
    :type negated: bool
    :param x: the variable to leave out, -1 for none
    :type x: int
    :param a: the first value of the interval
    :type a: int
    :param b: the last value of the interval
    :type b: int
    :param needed: the number of variables to write
    :type needed: int
    :param row: the next row of the explanation
    :type row: int
    :param out: the explanation
    :type out: NDArray

    :return: the next row
    :rtype: int
    """
    for y in range(len(domains)):
        if needed == 0:
            break
        if (
            y != x
            and alldifferent_bound(domains, parameters, negated, y, DOMAIN_MIN) >= a
            and alldifferent_bound(domains, parameters, negated, y, DOMAIN_MAX) <= b
        ):
            row = write_alldifferent_literal(out, row, parameters, negated, y, DOMAIN_MIN, a)
            row = write_alldifferent_literal(out, row, parameters, negated, y, DOMAIN_MAX, b)
            needed -= 1
    return row


@njit(cache=True, inline="always")
def count_inside(domains: NDArray, parameters: NDArray, negated: bool, x: int, b: int, inside: NDArray) -> None:
    """
    Counts the variables y other than x whose shifted values are inside [b - d, b], by the distance d = b - s_y_min,
    for d < len(inside).

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: either empty or the offsets o_y
    :type parameters: NDArray
    :param negated: True when the shifted values are negated
    :type negated: bool
    :param x: the variable to leave out, -1 for none
    :type x: int
    :param b: the last value of the intervals
    :type b: int
    :param inside: the counts, written in place: inside[d] is the number of variables with s_y_min = b - d
    :type inside: NDArray
    """
    inside[:] = 0
    for y in range(len(domains)):
        if y != x and alldifferent_bound(domains, parameters, negated, y, DOMAIN_MAX) <= b:
            d = b - alldifferent_bound(domains, parameters, negated, y, DOMAIN_MIN)
            if d < len(inside):
                inside[d] += 1


@njit(cache=True)
def explain_alldifferent(
    domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray
) -> int:
    """
    Explains a literal, or a failure, of the alldifferent constraint on the shifted values s_y = y + o_y
    (design/proposals/lcg.md, 5.3), with one interval [a, b] of values and the bounds that the call read:

    - [x >= v]: a Hall interval [a, b] with a <= x_min and b >= v - 1, which b - a + 1 other variables fill; the
      explanation is [x >= a], and [y >= a] and [y <= b] for these variables; the smallest b is first, then the
      largest a;
    - [x <= v]: the same rule on the negated values;
    - a failure: an interval [a, b] with more than b - a + 1 variables inside, and the bounds of b - a + 2 of them.

    The two passes of the propagator read only the bounds of the start of the call, and each bound that they write
    comes from a Hall interval, or from adjacent Hall intervals, whose union is a Hall interval. Thus the interval
    exists for each literal that the call wrote. When none is found, the explanation falls back to the naive one.

    An interval of the other variables has at most n - 1 values. Thus a literal tries at most n values of b, and a
    failure at most n upper bounds, each with an O(n) count: O(n * n), against O(n log n) for the propagator. The
    counts use the first column of out, which has 2 * n rows, before the explanation is written: no allocation.

    :param domains: the bounds that the call read
    :type domains: NDArray
    :param parameters: either empty or the offsets o_y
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
    n = len(domains)
    # an interval of n - 1 values or more is never too small for the other variables; the counts are in rows that
    # the explanation overwrites only after the search
    inside = out[: max(n - 1, 0), EXPLAIN_VAR_IDX]
    if var_idx >= 0:
        negated = side == DOMAIN_MAX
        offset = int(parameters[var_idx]) if len(parameters) != 0 else 0
        v = -(value + offset) if negated else value + offset
        x_min = alldifferent_bound(domains, parameters, negated, var_idx, DOMAIN_MIN)
        for b in range(v - 1, x_min + n - 1):
            count_inside(domains, parameters, negated, var_idx, b, inside)
            found = 0
            for d in range(n - 1):
                found += inside[d]
                a = b - d
                if a <= x_min and found >= d + 1:
                    row = write_alldifferent_literal(out, 0, parameters, negated, var_idx, DOMAIN_MIN, a)
                    return write_alldifferent_interval(domains, parameters, negated, var_idx, a, b, d + 1, row, out)
    else:
        for z in range(n):
            b = alldifferent_bound(domains, parameters, False, z, DOMAIN_MAX)
            tried = False
            for y in range(z):
                if alldifferent_bound(domains, parameters, False, y, DOMAIN_MAX) == b:
                    tried = True
                    break
            if tried:
                continue
            count_inside(domains, parameters, False, -1, b, inside)
            found = 0
            for d in range(n - 1):
                found += inside[d]
                if found > d + 1:
                    return write_alldifferent_interval(domains, parameters, False, -1, b - d, b, d + 2, 0, out)
    return explain_naive(domains, parameters, var_idx, side, value, out)
