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
"""
The rules of the comparisons x = y, x != y, x = c, x != c and x <= y + c, for the propagators that post them and for
their reified and half-reified forms.

A filter function narrows the domains for a comparison that must hold. A decide function reads the bounds only, and
tells if the comparison holds. A propagator with a boolean b filters the comparison, or its negation, when b is fixed,
and fixes b when the bounds decide the comparison.

A guard function writes the guards of x and y (see nucs.propagators.guards), when the call decided nothing. Its last
parameter is the status of the call, which it returns. x and y are the last variables of each propagator, so the guard
functions count them from the end: 0 is x and 1 is y when there is a y. b has no guard: each change of b needs a call.
The guards of a half reification look only at what can make b false. A change that makes the comparison always hold
filters nothing, so it needs no call, and the entailment can be found later.

No bound that these functions write can overflow int32: each of them first tests that a value is left.
"""

from numba import njit  # type: ignore
from numpy.typing import NDArray

from nucs.constants import DOMAIN_MAX, DOMAIN_MIN, PROP_CONSISTENCY, PROP_ENTAILMENT, PROP_INCONSISTENCY
from nucs.propagators.explanations import INT32_MAX, INT32_MIN
from nucs.propagators.guards import (
    clear_guard,
    guard_inner_value,
    guard_value,
    guard_value_and_neighbor,
    write_guard,
)


@njit(cache=True, inline="always")
def filter_eq(x: NDArray, y: NDArray) -> int:
    """
    Filters :math:`x = y`: the two domains become their intersection.

    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment)
    :rtype: int
    """
    new_min = max(x[DOMAIN_MIN], y[DOMAIN_MIN])
    new_max = min(x[DOMAIN_MAX], y[DOMAIN_MAX])
    if new_min > new_max:
        return PROP_INCONSISTENCY
    x[DOMAIN_MIN] = y[DOMAIN_MIN] = new_min
    x[DOMAIN_MAX] = y[DOMAIN_MAX] = new_max
    return PROP_ENTAILMENT if new_min == new_max else PROP_CONSISTENCY


@njit(cache=True, inline="always")
def filter_eq_c(x: NDArray, c: int) -> int:
    """
    Filters :math:`x = c`: x is fixed to c.

    :param x: the domain of x
    :type x: NDArray
    :param c: the constant
    :type c: int

    :return: PROP_INCONSISTENCY or PROP_ENTAILMENT
    :rtype: int
    """
    if c < x[DOMAIN_MIN] or c > x[DOMAIN_MAX]:
        return PROP_INCONSISTENCY
    x[:] = c
    return PROP_ENTAILMENT


@njit(cache=True, inline="always")
def filter_neq_c(x: NDArray, c: int) -> int:
    """
    Filters :math:`x \\neq c`: c goes from the domain of x when it is a bound. The comparison then always holds.

    :param x: the domain of x
    :type x: NDArray
    :param c: the constant
    :type c: int

    :return: the status of the propagation (consistency, inconsistency or entailment)
    :rtype: int
    """
    if x[DOMAIN_MIN] > c or x[DOMAIN_MAX] < c:
        return PROP_ENTAILMENT
    if x[DOMAIN_MIN] == c:
        if x[DOMAIN_MAX] == c:
            return PROP_INCONSISTENCY
        x[DOMAIN_MIN] = c + 1
        return PROP_ENTAILMENT
    if x[DOMAIN_MAX] == c:
        x[DOMAIN_MAX] = c - 1
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def filter_neq(x: NDArray, y: NDArray) -> int:
    """
    Filters :math:`x \\neq y`. Only a fixed variable filters: its value goes from the other domain when it is on a bound.

    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment)
    :rtype: int
    """
    if x[DOMAIN_MAX] < y[DOMAIN_MIN] or y[DOMAIN_MAX] < x[DOMAIN_MIN]:
        return PROP_ENTAILMENT
    if x[DOMAIN_MIN] == x[DOMAIN_MAX]:
        return filter_neq_c(y, x[DOMAIN_MIN])
    if y[DOMAIN_MIN] == y[DOMAIN_MAX]:
        return filter_neq_c(x, y[DOMAIN_MIN])
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def filter_leq_c(x: NDArray, y: NDArray, c: int) -> int:
    """
    Filters :math:`x \\leq y + c`. Its negation is :math:`y \\leq x - 1 - c`.

    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray
    :param c: the constant
    :type c: int

    :return: the status of the propagation (consistency, inconsistency or entailment)
    :rtype: int
    """
    # int: without the JIT, the sum of two int32 stays an int32 and overflows
    new_max = int(y[DOMAIN_MAX]) + c
    new_min = int(x[DOMAIN_MIN]) - c
    if x[DOMAIN_MIN] > new_max:
        return PROP_INCONSISTENCY
    x[DOMAIN_MAX] = min(x[DOMAIN_MAX], new_max)
    y[DOMAIN_MIN] = max(y[DOMAIN_MIN], new_min)
    return PROP_ENTAILMENT if x[DOMAIN_MAX] <= int(y[DOMAIN_MIN]) + c else PROP_CONSISTENCY


@njit(cache=True, inline="always")
def decide_eq(x: NDArray, y: NDArray) -> int:
    """
    Tells if :math:`x = y` holds.

    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray

    :return: PROP_ENTAILMENT when it always holds, PROP_INCONSISTENCY when it never does, else PROP_CONSISTENCY
    :rtype: int
    """
    if x[DOMAIN_MAX] < y[DOMAIN_MIN] or y[DOMAIN_MAX] < x[DOMAIN_MIN]:
        return PROP_INCONSISTENCY
    if x[DOMAIN_MIN] == x[DOMAIN_MAX] and y[DOMAIN_MIN] == y[DOMAIN_MAX]:  # they are not disjoint: the same value
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def decide_eq_c(x: NDArray, c: int) -> int:
    """
    Tells if :math:`x = c` holds.

    :param x: the domain of x
    :type x: NDArray
    :param c: the constant
    :type c: int

    :return: PROP_ENTAILMENT when it always holds, PROP_INCONSISTENCY when it never does, else PROP_CONSISTENCY
    :rtype: int
    """
    if x[DOMAIN_MIN] > c or x[DOMAIN_MAX] < c:
        return PROP_INCONSISTENCY
    if x[DOMAIN_MIN] == x[DOMAIN_MAX]:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def decide_leq_c(x: NDArray, y: NDArray, c: int) -> int:
    """
    Tells if :math:`x \\leq y + c` holds.

    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray
    :param c: the constant
    :type c: int

    :return: PROP_ENTAILMENT when it always holds, PROP_INCONSISTENCY when it never does, else PROP_CONSISTENCY
    :rtype: int
    """
    if x[DOMAIN_MIN] > int(y[DOMAIN_MAX]) + c:
        return PROP_INCONSISTENCY
    if x[DOMAIN_MAX] <= int(y[DOMAIN_MIN]) + c:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def negate(status: int) -> int:
    """
    Returns what the bounds decide for the negation of a comparison.

    :param status: what the bounds decide for the comparison: the result of a decide function
    :type status: int

    :return: PROP_ENTAILMENT when it always holds, PROP_INCONSISTENCY when it never does, else PROP_CONSISTENCY
    :rtype: int
    """
    if status == PROP_ENTAILMENT:
        return PROP_INCONSISTENCY
    if status == PROP_INCONSISTENCY:
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def fix_reified(b: NDArray, status: int) -> int:
    """
    Fixes a free b that is true if and only if a comparison holds, when the bounds decide the comparison.

    :param b: the domain of b
    :type b: NDArray
    :param status: what the bounds decide for the comparison: the result of a decide function
    :type status: int

    :return: PROP_CONSISTENCY or PROP_ENTAILMENT
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        return PROP_CONSISTENCY
    b[:] = 1 if status == PROP_ENTAILMENT else 0
    return PROP_ENTAILMENT


@njit(cache=True, inline="always")
def fix_implying(b: NDArray, status: int) -> int:
    """
    Fixes a free b that implies a comparison: b is false when the comparison never holds. When the comparison always holds,
    b stays free.

    :param b: the domain of b
    :type b: NDArray
    :param status: what the bounds decide for the comparison: the result of a decide function
    :type status: int

    :return: PROP_CONSISTENCY or PROP_ENTAILMENT
    :rtype: int
    """
    if status == PROP_INCONSISTENCY:
        b[:] = 0
        return PROP_ENTAILMENT
    return status


@njit(cache=True, inline="always")
def common_value(x: NDArray, y: NDArray) -> int:
    """
    Returns the value in the middle of the intersection of two domains. The next guards then come after a change that
    removes half of the intersection or more.

    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y, not disjoint from x
    :type y: NDArray

    :return: a value of the two domains
    :rtype: int
    """
    return (int(max(x[DOMAIN_MIN], y[DOMAIN_MIN])) + int(min(x[DOMAIN_MAX], y[DOMAIN_MAX]))) >> 1


@njit(cache=True, inline="always")
def guard_possible_eq_c(prop_state: NDArray, c: int, status: int) -> int:
    """
    Writes the guard for :math:`x = c` that is possible: x keeps c.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param c: the constant
    :type c: int
    :param status: the status of the call
    :type status: int

    :return: the status of the call
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        guard_value(prop_state, 1, 0, c)
    return status


@njit(cache=True, inline="always")
def guard_undecided_eq_c(prop_state: NDArray, x: NDArray, c: int, status: int) -> int:
    """
    Writes the guard for :math:`x = c` that the bounds do not decide: x keeps c and one more value.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param x: the domain of x
    :type x: NDArray
    :param c: the constant
    :type c: int
    :param status: the status of the call
    :type status: int

    :return: the status of the call
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        guard_value_and_neighbor(prop_state, 1, 0, x, c)
    return status


@njit(cache=True, inline="always")
def guard_neq_c(prop_state: NDArray, c: int, status: int) -> int:
    """
    Writes the guard for :math:`x \\neq c` that must hold and filters nothing: c is inside the domain of x.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param c: the constant
    :type c: int
    :param status: the status of the call
    :type status: int

    :return: the status of the call
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        guard_inner_value(prop_state, 1, 0, c)
    return status


@njit(cache=True, inline="always")
def guard_possible_eq(prop_state: NDArray, x: NDArray, y: NDArray, status: int) -> int:
    """
    Writes the guards for :math:`x = y` that is possible: x and y keep a common value.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray
    :param status: the status of the call
    :type status: int

    :return: the status of the call
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        value = common_value(x, y)
        guard_value(prop_state, 2, 0, value)
        guard_value(prop_state, 2, 1, value)
    return status


@njit(cache=True, inline="always")
def guard_undecided_eq(prop_state: NDArray, x: NDArray, y: NDArray, status: int) -> int:
    """
    Writes the guards for :math:`x = y` that the bounds do not decide: x and y keep a common value, and one of them
    keeps one more value.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray
    :param status: the status of the call
    :type status: int

    :return: the status of the call
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        value = common_value(x, y)
        if x[DOMAIN_MIN] < x[DOMAIN_MAX]:
            guard_value_and_neighbor(prop_state, 2, 0, x, value)
            guard_value(prop_state, 2, 1, value)
        else:
            guard_value(prop_state, 2, 0, value)
            guard_value_and_neighbor(prop_state, 2, 1, y, value)
    return status


@njit(cache=True, inline="always")
def guard_neq(prop_state: NDArray, x: NDArray, y: NDArray, status: int) -> int:
    """
    Writes the guards for :math:`x \\neq y` that must hold and filters nothing.

    The two variables keep a common value, so the guards are also correct after a backtrack to a node where b is free and
    the bounds must not decide the comparison. When x is bound, its value is inside the domain of y. Its guard is
    necessary, although x does not change below this node: an old guard for another value would not agree with that of y.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray
    :param status: the status of the call
    :type status: int

    :return: the status of the call
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        if x[DOMAIN_MIN] == x[DOMAIN_MAX]:
            guard_value(prop_state, 2, 0, int(x[DOMAIN_MIN]))
            guard_inner_value(prop_state, 2, 1, int(x[DOMAIN_MIN]))
        elif y[DOMAIN_MIN] == y[DOMAIN_MAX]:
            guard_inner_value(prop_state, 2, 0, int(y[DOMAIN_MIN]))
            guard_value(prop_state, 2, 1, int(y[DOMAIN_MIN]))
        else:
            value = common_value(x, y)
            guard_value_and_neighbor(prop_state, 2, 0, x, value)
            guard_value_and_neighbor(prop_state, 2, 1, y, value)
    return status


@njit(cache=True, inline="always")
def guard_possible_leq_c(prop_state: NDArray, x: NDArray, y: NDArray, c: int, status: int) -> int:
    """
    Writes the guards for :math:`x \\leq y + c` that is possible: x_min <= t <= y_max + c, for a value t between the two.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray
    :param c: the constant
    :type c: int
    :param status: the status of the call
    :type status: int

    :return: the status of the call
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        t = (int(x[DOMAIN_MIN]) + int(y[DOMAIN_MAX]) + c) >> 1
        write_guard(prop_state, 2, 0, t + 1, INT32_MIN)
        write_guard(prop_state, 2, 1, INT32_MAX, t - c - 1)
    return status


@njit(cache=True, inline="always")
def guard_undecided_leq_c(prop_state: NDArray, x: NDArray, y: NDArray, c: int, status: int) -> int:
    """
    Writes the guards for :math:`x \\leq y + c` that the bounds do not decide: x_min <= t <= y_max + c, and
    y_min + c < u <= x_max, for a value t and a value u.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param x: the domain of x
    :type x: NDArray
    :param y: the domain of y
    :type y: NDArray
    :param c: the constant
    :type c: int
    :param status: the status of the call
    :type status: int

    :return: the status of the call
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        t = (int(x[DOMAIN_MIN]) + int(y[DOMAIN_MAX]) + c) >> 1
        u = (int(x[DOMAIN_MAX]) + int(y[DOMAIN_MIN]) + c + 1) >> 1
        write_guard(prop_state, 2, 0, t + 1, u - 1)
        write_guard(prop_state, 2, 1, u - c, t - c - 1)
    return status


@njit(cache=True, inline="always")
def clear_guards(prop_state: NDArray, status: int) -> int:
    """
    Clears the guards of x and y, for :math:`x = y` or :math:`x \\leq y + c` that must hold.

    Each new bound of one variable can then filter the other one. It is not sufficient to write no guard: the guards that
    a call wrote before b was fixed would stay.

    :param prop_state: the state block of the propagator
    :type prop_state: NDArray
    :param status: the status of the call
    :type status: int

    :return: the status of the call
    :rtype: int
    """
    if status == PROP_CONSISTENCY:
        clear_guard(prop_state, 2, 0)
        clear_guard(prop_state, 2, 1)
    return status
