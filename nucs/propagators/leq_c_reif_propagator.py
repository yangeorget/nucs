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
from nucs.propagators.explanations import write_literal


def get_complexity_leq_c_reif(n: int, parameters: NDArray) -> int:
    """
    Returns the time complexity of the propagator as an int.

    :param n: the number of variables
    :type n: int
    :param parameters: the parameters, unused here
    :type parameters: NDArray

    :return: an int
    :rtype: int
    """
    return 1


@njit(cache=True)
def get_triggers_leq_c_reif(n: int, variable: int, parameters: NDArray) -> int:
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
def compute_domains_leq_c_reif(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`b <=> x \\leq y + a_0`.

    :param domains: the domains of the variables, b is the first domain, x is the second, y is the third
    :type domains: NDArray
    :param parameters: the parameters of the propagator, a_0 is the constant added to y
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    y = domains[2]
    c = parameters[0]
    # b is fixed to 1: enforce x <= y + c.
    if b[DOMAIN_MIN] == 1:
        x[DOMAIN_MAX] = min(x[DOMAIN_MAX], y[DOMAIN_MAX] + c)
        y[DOMAIN_MIN] = max(y[DOMAIN_MIN], x[DOMAIN_MIN] - c)
        if x[DOMAIN_MIN] > x[DOMAIN_MAX] or y[DOMAIN_MIN] > y[DOMAIN_MAX]:
            return PROP_INCONSISTENCY
        # The relation can no longer be violated.
        if x[DOMAIN_MAX] <= y[DOMAIN_MIN] + c:
            return PROP_ENTAILMENT
        return PROP_CONSISTENCY
    # b is fixed to 0: enforce the negation x >= y + c + 1.
    if b[DOMAIN_MAX] == 0:
        x[DOMAIN_MIN] = max(x[DOMAIN_MIN], y[DOMAIN_MIN] + c + 1)
        y[DOMAIN_MAX] = min(y[DOMAIN_MAX], x[DOMAIN_MAX] - c - 1)
        if x[DOMAIN_MIN] > x[DOMAIN_MAX] or y[DOMAIN_MIN] > y[DOMAIN_MAX]:
            return PROP_INCONSISTENCY
        # The negated relation can no longer be violated.
        if x[DOMAIN_MIN] >= y[DOMAIN_MAX] + c + 1:
            return PROP_ENTAILMENT
        return PROP_CONSISTENCY
    # b is free: fix it as soon as the relation is decided by the bounds of x and y.
    if x[DOMAIN_MAX] <= y[DOMAIN_MIN] + c:
        b[:] = 1
        return PROP_ENTAILMENT
    if x[DOMAIN_MIN] > y[DOMAIN_MAX] + c:
        b[:] = 0
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True)
def explain_leq_c_reif(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of b <-> x <= y + c, and of b -> x <= y + c, whose inferences are a part of
    these (design/proposals/lcg.md, 5.1).

    When b = 1, the call lowers the maximum of x and raises the minimum of y; when b = 0, it does the opposite, for
    x >= y + c + 1. Thus the side of a literal of x or y tells the value of b. When b is free, the call fixes b.

    :param domains: the bounds of b, x and y when the call read them
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param var_idx: the variable of the literal, 0 for b, 1 for x, 2 for y, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [v >= value], DOMAIN_MAX for [v <= value]
    :type side: int
    :param value: the value of the literal
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    c = int(parameters[0])
    if var_idx == 1:
        if side == DOMAIN_MAX:
            row = write_literal(out, 0, 0, DOMAIN_MIN, 1)
            return write_literal(out, row, 2, DOMAIN_MAX, value - c)
        row = write_literal(out, 0, 0, DOMAIN_MAX, 0)
        return write_literal(out, row, 2, DOMAIN_MIN, value - c - 1)
    if var_idx == 2:
        if side == DOMAIN_MIN:
            row = write_literal(out, 0, 0, DOMAIN_MIN, 1)
            return write_literal(out, row, 1, DOMAIN_MIN, value + c)
        row = write_literal(out, 0, 0, DOMAIN_MAX, 0)
        return write_literal(out, row, 1, DOMAIN_MAX, value + c + 1)
    if (var_idx < 0 and domains[0, DOMAIN_MIN] == 1) or (var_idx == 0 and side == DOMAIN_MAX):
        # x <= y + c is false
        row = write_literal(out, 0, 0, DOMAIN_MIN, 1) if var_idx < 0 else 0
        row = write_literal(out, row, 1, DOMAIN_MIN, domains[1, DOMAIN_MIN])
        return write_literal(out, row, 2, DOMAIN_MAX, domains[1, DOMAIN_MIN] - c - 1)
    # x <= y + c is true
    row = write_literal(out, 0, 0, DOMAIN_MAX, 0) if var_idx < 0 else 0
    row = write_literal(out, row, 1, DOMAIN_MAX, domains[1, DOMAIN_MAX])
    return write_literal(out, row, 2, DOMAIN_MIN, domains[1, DOMAIN_MAX] - c)
