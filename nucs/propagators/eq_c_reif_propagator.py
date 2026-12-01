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


def get_complexity_eq_c_reif(n: int, parameters: NDArray) -> int:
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
def get_triggers_eq_c_reif(n: int, variable: int, parameters: NDArray) -> int:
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
def compute_domains_eq_c_reif(domains: NDArray, parameters: NDArray, prop_state: NDArray) -> int:
    """
    Implements :math:`b <=> x = c`.

    :param domains: the domains of the variables, b is the first domain, x is the second domain
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param prop_state: this propagator's state block (unused)
    :type prop_state: NDArray

    :return: the status of the propagation (consistency, inconsistency or entailment) as an int
    :rtype: int
    """
    b = domains[0]
    x = domains[1]
    c = int(parameters[0])
    if b[DOMAIN_MAX] == 0:
        if x[DOMAIN_MIN] == c:
            x[DOMAIN_MIN] = c + 1
            if x[DOMAIN_MIN] > x[DOMAIN_MAX]:
                return PROP_INCONSISTENCY
        if x[DOMAIN_MAX] == c:
            x[DOMAIN_MAX] = c - 1
            if x[DOMAIN_MIN] > x[DOMAIN_MAX]:
                return PROP_INCONSISTENCY
    elif b[DOMAIN_MIN] == 1:
        if c < x[DOMAIN_MIN] or c > x[DOMAIN_MAX]:
            return PROP_INCONSISTENCY
        else:
            x[:] = c
            return PROP_ENTAILMENT
    if x[DOMAIN_MIN] > c or x[DOMAIN_MAX] < c:
        b[:] = 0
        return PROP_ENTAILMENT
    elif x[DOMAIN_MIN] == c and x[DOMAIN_MAX] == c:
        b[:] = 1
        return PROP_ENTAILMENT
    return PROP_CONSISTENCY


@njit(cache=True, inline="always")
def explain_reified_eq_c(domains: NDArray, c: int, b_true_means_eq: bool, var_idx: int, side: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of a reification of x = c or x != c for a constant c (design/proposals/lcg.md,
    5.1): b <-> x = c, b <-> x != c, and their half reifications, whose inferences are a part of these.

    The domains are b, then x. When b means x = c, the call fixes x to c, or fails on an x without c. When b means
    x != c, the call moves the bound of x that is c, or fails on x = c. When b is free, the call fixes b.

    :param domains: the bounds of b and x when the call read them
    :type domains: NDArray
    :param c: the constant
    :type c: int
    :param b_true_means_eq: True when b = 1 means x = c, False when b = 1 means x != c
    :type b_true_means_eq: bool
    :param var_idx: the variable of the literal, 0 for b, 1 for x, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [v >= value], DOMAIN_MAX for [v <= value]
    :type side: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    # the literals of b that mean x = c and x != c
    eq_side = DOMAIN_MIN if b_true_means_eq else DOMAIN_MAX
    eq_value = 1 if b_true_means_eq else 0
    neq_side = DOMAIN_MAX if b_true_means_eq else DOMAIN_MIN
    b_means_eq = domains[0, eq_side] == eq_value
    if var_idx == 1:
        if b_means_eq:
            return write_literal(out, 0, 0, eq_side, eq_value)
        # the bound of x that moved was c
        row = write_literal(out, 0, 0, neq_side, 1 - eq_value)
        return write_literal(out, row, 1, side, c)
    if (var_idx < 0 and b_means_eq) or (var_idx == 0 and side == neq_side):
        # x has no c
        row = write_literal(out, 0, 0, eq_side, eq_value) if var_idx < 0 else 0
        if domains[1, DOMAIN_MIN] > c:
            return write_literal(out, row, 1, DOMAIN_MIN, c + 1)
        return write_literal(out, row, 1, DOMAIN_MAX, c - 1)
    # x is c
    row = write_literal(out, 0, 0, neq_side, 1 - eq_value) if var_idx < 0 else 0
    row = write_literal(out, row, 1, DOMAIN_MIN, c)
    return write_literal(out, row, 1, DOMAIN_MAX, c)


@njit(cache=True)
def explain_eq_c_reif(domains: NDArray, parameters: NDArray, var_idx: int, side: int, value: int, out: NDArray) -> int:
    """
    Explains a literal, or a failure, of b <-> x = c, and of b -> x = c, whose inferences are a part of these.

    :param domains: the bounds of b and x when the call read them
    :type domains: NDArray
    :param parameters: c is the first parameter
    :type parameters: NDArray
    :param var_idx: the variable of the literal, 0 for b, 1 for x, -1 for a failure
    :type var_idx: int
    :param side: DOMAIN_MIN for [v >= value], DOMAIN_MAX for [v <= value]
    :type side: int
    :param value: the value of the literal, unused here
    :type value: int
    :param out: the explanation
    :type out: NDArray

    :return: the number of rows written in out
    :rtype: int
    """
    return explain_reified_eq_c(domains, int(parameters[0]), True, var_idx, side, out)
